//===- SimpleHttpServer.cpp - Minimal HTTP/1.1 server ---------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "SimpleHttpServer.h"
#include "llvm/ADT/ScopeExit.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <climits>
#include <cstring>
#include <iostream>
#include <list>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <strings.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace buddy {
namespace server {

namespace {

std::string trim(std::string value) {
  auto isSpace = [](unsigned char c) { return std::isspace(c); };
  value.erase(value.begin(),
              std::find_if(value.begin(), value.end(),
                           [&](unsigned char c) { return !isSpace(c); }));
  value.erase(std::find_if(value.rbegin(), value.rend(),
                           [&](unsigned char c) { return !isSpace(c); })
                  .base(),
              value.end());
  return value;
}

std::string lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return value;
}

bool retryAcceptImmediately(int error) {
  if (error == EINTR || error == EAGAIN || error == EWOULDBLOCK ||
      error == ECONNABORTED || error == ECONNRESET || error == ETIMEDOUT)
    return true;
#ifdef __linux__
  // Linux accept(2) can surface a pending error on the incoming connection.
  // The listening socket remains usable.
  return error == ENETDOWN || error == EPROTO || error == ENOPROTOOPT ||
         error == EHOSTDOWN || error == ENONET || error == EHOSTUNREACH ||
         error == EOPNOTSUPP || error == ENETUNREACH || error == EPERM;
#else
  return false;
#endif
}

std::string reasonPhrase(int status) {
  switch (status) {
  case 200:
    return "OK";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 405:
    return "Method Not Allowed";
  case 429:
    return "Too Many Requests";
  case 499:
    return "Client Closed Request";
  case 500:
    return "Internal Server Error";
  case 503:
    return "Service Unavailable";
  case 504:
    return "Gateway Timeout";
  default:
    return "OK";
  }
}

bool sendAll(int fd, const std::string &data, std::chrono::seconds timeout) {
  using namespace std::chrono;
  const bool timed = timeout.count() != 0;
  const auto deadline = steady_clock::now() + timeout;
  size_t sent = 0;
  while (sent < data.size()) {
    if (timed && steady_clock::now() >= deadline)
      return false;
    auto n = ::send(fd, data.data() + sent, data.size() - sent,
                    MSG_NOSIGNAL | (timed ? MSG_DONTWAIT : 0));
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR)
      continue;
    if (!timed || !n || (errno != EAGAIN && errno != EWOULDBLOCK))
      return false;

    // poll takes an int in milliseconds. Long waits may need several polls.
    auto left = ceil<milliseconds>(deadline - steady_clock::now()).count();
    if (left <= 0)
      return false;
    pollfd socket{fd, POLLOUT, 0};
    if (::poll(&socket, 1, std::min<decltype(left)>(left, INT_MAX)) < 0 &&
        errno != EINTR)
      return false;
  }
  return true;
}

bool readHttpRequest(int fd, HttpRequest &request) {
  std::string raw;
  char buf[4096];
  size_t headerEnd = std::string::npos;

  while ((headerEnd = raw.find("\r\n\r\n")) == std::string::npos) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0)
      return false;
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > 1024 * 1024)
      return false;
  }

  std::string header = raw.substr(0, headerEnd);
  std::istringstream hs(header);
  std::string requestLine;
  if (!std::getline(hs, requestLine))
    return false;
  if (!requestLine.empty() && requestLine.back() == '\r')
    requestLine.pop_back();

  std::istringstream rl(requestLine);
  std::string target;
  std::string version;
  if (!(rl >> request.method >> target >> version))
    return false;

  auto queryPos = target.find('?');
  request.path = target.substr(0, queryPos);
  if (queryPos != std::string::npos)
    request.query = target.substr(queryPos + 1);

  std::string line;
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    auto colon = line.find(':');
    if (colon == std::string::npos)
      continue;
    request.headers[lower(trim(line.substr(0, colon)))] =
        trim(line.substr(colon + 1));
  }

  size_t contentLength = 0;
  auto it = request.headers.find("content-length");
  if (it != request.headers.end())
    contentLength = static_cast<size_t>(std::stoull(it->second));

  request.body = raw.substr(headerEnd + 4);
  while (request.body.size() < contentLength) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0)
      return false;
    request.body.append(buf, static_cast<size_t>(n));
  }
  if (request.body.size() > contentLength)
    request.body.resize(contentLength);

  return true;
}

} // namespace

ResponseWriter::ResponseWriter(int fd, std::chrono::seconds timeout,
                               bool headersOnly)
    : fd(fd), timeout(timeout), headersOnly(headersOnly) {}

bool ResponseWriter::cancelled() noexcept {
  if (!failed.load()) {
    // A read EOF can be a client waiting for the response after SHUT_WR.
    // Probe only for socket failures, without consuming data or blocking.
    pollfd socket{fd, 0, 0};
    if (::poll(&socket, 1, 0) > 0 &&
        (socket.revents & (POLLERR | POLLHUP | POLLNVAL)))
      failed.store(true);
  }
  return failed.load();
}

bool ResponseWriter::sendResponse(const HttpResponse &response) {
  if (responseStarted)
    return false;
  responseStarted = true;
  std::ostringstream os;
  os << "HTTP/1.1 " << response.status << " " << reasonPhrase(response.status)
     << "\r\n";
  os << "Content-Type: " << response.contentType << "\r\n";
  os << "Content-Length: " << response.body.size() << "\r\n";
  os << "Connection: close\r\n";
  for (const auto &kv : response.headers)
    os << kv.first << ": " << kv.second << "\r\n";
  os << "\r\n";
  if (!headersOnly)
    os << response.body;
  return writeRaw(os.str());
}

bool ResponseWriter::startSse(int status) {
  if (responseStarted)
    return false;
  responseStarted = true;
  sseStarted = true;
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " " << reasonPhrase(status) << "\r\n";
  os << "Content-Type: text/event-stream\r\n";
  os << "Cache-Control: no-cache\r\n";
  os << "Connection: close\r\n";
  os << "X-Accel-Buffering: no\r\n";
  os << "\r\n";
  return writeRaw(os.str());
}

bool ResponseWriter::writeSseData(const std::string &data) {
  if (!sseStarted)
    return false;
  return writeRaw("data: " + data + "\n\n");
}

bool ResponseWriter::writeSseEvent(const std::string &event,
                                   const std::string &data) {
  if (!sseStarted)
    return false;
  return writeRaw("event: " + event + "\ndata: " + data + "\n\n");
}

bool ResponseWriter::writeRaw(const std::string &data) {
  if (failed.load() || !sendAll(fd, data, timeout)) {
    failed.store(true);
    return false;
  }
  return true;
}

void SimpleHttpServer::get(const std::string &path, HttpHandler handler) {
  getHandlers[path] = std::move(handler);
}

void SimpleHttpServer::post(const std::string &path, HttpHandler handler) {
  postHandlers[path] = std::move(handler);
}

void SimpleHttpServer::stop() {
  std::lock_guard<std::mutex> lock(mutex);
  // The accepting thread owns close(). Wake it even when no clients arrive.
  if (listener >= 0) {
    ::shutdown(listener, SHUT_RDWR);
    listener = -1;
    stopped.notify_one();
  }
}

void SimpleHttpServer::listen(const std::string &host, int port,
                              std::function<void()> onListening) {
  int serverFd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (serverFd < 0)
    throw std::runtime_error("socket failed: " + std::string(strerror(errno)));

  int yes = 1;
  setsockopt(serverFd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    ::close(serverFd);
    throw std::runtime_error("invalid bind address: " + host);
  }

  if (::bind(serverFd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    std::string err = strerror(errno);
    ::close(serverFd);
    throw std::runtime_error("bind failed: " + err);
  }

  if (::listen(serverFd, 64) < 0) {
    std::string err = strerror(errno);
    ::close(serverFd);
    throw std::runtime_error("listen failed: " + err);
  }

  struct Connection {
    int fd;
    std::thread worker;
  };
  std::list<Connection> active, finished;
  {
    std::lock_guard<std::mutex> lock(mutex);
    listener = serverFd;
  }
  llvm::scope_exit cleanup([&] {
    stop();
    ::close(serverFd);
    // After stop no worker can move between lists. Interrupt incomplete
    // reads and join every worker before the app releases its plugins.
    {
      std::lock_guard<std::mutex> lock(mutex);
      for (auto &client : active)
        if (client.fd >= 0)
          ::shutdown(client.fd, SHUT_RDWR);
    }
    for (auto &client : active)
      client.worker.join();
    for (auto &client : finished)
      client.worker.join();
  });
  std::cerr << "[buddy-server] listening on http://" << host << ":" << port
            << "\n";
  if (onListening)
    onListening();

  using namespace std::chrono_literals;
  constexpr auto initialBackoff = 10ms;
  auto backoff = initialBackoff;
  while (true) {
    int clientFd = ::accept(serverFd, nullptr, nullptr);
    const int error = errno;
    std::unique_lock<std::mutex> lock(mutex);
    if (listener < 0) {
      if (clientFd >= 0)
        ::close(clientFd);
      return;
    }
    if (clientFd < 0) {
      if (retryAcceptImmediately(error))
        continue;
      if (error == EMFILE || error == ENFILE || error == ENOBUFS ||
          error == ENOMEM) {
        // Leave the mutex free for workers to close their sockets and for
        // stop() to interrupt the wait while resources are exhausted.
        if (stopped.wait_for(lock, backoff, [this] { return listener < 0; }))
          return;
        backoff = std::min(backoff * 2, 500ms);
        continue;
      }
      throw std::runtime_error("accept failed: " +
                               std::string(strerror(error)));
    }
    backoff = initialBackoff;
    auto client = active.end();
    try {
      client = active.insert(active.end(), Connection{clientFd, {}});
      client->worker = std::thread([&, client] {
        handleClient(client->fd);
        std::lock_guard<std::mutex> lock(mutex);
        ::close(client->fd);
        client->fd = -1;
        if (listener >= 0)
          finished.splice(finished.end(), active, client);
      });
    } catch (...) {
      ::close(clientFd);
      if (client != active.end())
        active.erase(client);
      throw;
    }
    // Reap completed threads on each accept without blocking workers.
    std::list<Connection> retired;
    retired.swap(finished);
    lock.unlock();
    for (auto &connection : retired)
      connection.worker.join();
  }
}

void SimpleHttpServer::handleClient(int clientFd) {
  HttpRequest request;
  bool valid = false;
  try {
    valid = readHttpRequest(clientFd, request);
  } catch (const std::exception &ex) {
    if (!router) {
      ResponseWriter(clientFd).sendResponse(jsonResponse(
          500, std::string("{\"error\":\"") + ex.what() + "\"}\n"));
      return;
    }
  }
  ResponseWriter writer(clientFd, timeout, router && request.method == "HEAD");
  try {
    if (!valid) {
      writer.sendResponse(textResponse(400, "bad request\n"));
      return;
    }
    if (router)
      return router(request, writer);

    const auto &handlers = request.method == "GET" ? getHandlers : postHandlers;
    auto it = handlers.find(request.path);
    if (it == handlers.end()) {
      writer.sendResponse(jsonResponse(404, "{\"error\":\"not found\"}\n"));
      return;
    }

    it->second(request, writer);
  } catch (const std::exception &ex) {
    if (!writer.hasStarted())
      writer.sendResponse(jsonResponse(500, std::string("{\"error\":\"") +
                                                ex.what() + "\"}\n"));
  }
}

HttpResponse jsonResponse(int status, const std::string &body) {
  HttpResponse response;
  response.status = status;
  response.contentType = "application/json";
  response.body = body;
  return response;
}

HttpResponse textResponse(int status, const std::string &body) {
  HttpResponse response;
  response.status = status;
  response.contentType = "text/plain";
  response.body = body;
  return response;
}

} // namespace server
} // namespace buddy
