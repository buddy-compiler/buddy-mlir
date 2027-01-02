//===- AcceptFault.c - Inject a transient error into the test listener ----===//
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

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>

int __real_accept(int fd, struct sockaddr *address, socklen_t *size);

// Only the listener calls accept. Consume each fault request once so the
// test can exercise a running server with connections already in progress.
int __wrap_accept(int fd, struct sockaddr *address, socklen_t *size) {
  static int error, remaining;
  if (!remaining) {
    const char *path = getenv("BUDDY_TEST_ACCEPT_FAULT");
    FILE *fault = path ? fopen(path, "r") : NULL;
    if (fault) {
      if (fscanf(fault, "%d %d", &error, &remaining) == 2)
        remove(path);
      fclose(fault);
    }
  }
  if (remaining > 0) {
    --remaining;
    errno = error;
    return -1;
  }
  return __real_accept(fd, address, size);
}
