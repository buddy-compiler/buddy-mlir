#include <stdarg.h>
#include <stdint.h>

#define UART ((volatile uint32_t *)0x00050000UL)
#define SIGNATURE ((volatile uint32_t *)0x80010000UL)

/* Only the "%d %d\n" format used by the matrix demo is needed here. */
static void uart_putc(char byte) {
  while ((UART[5] & 0x20) == 0) {
  }
  UART[0] = (unsigned char)byte;
  __asm__ volatile("fence iorw, iorw" ::: "memory");
}

static int print_int(int x) {
  char digits[10];
  uint32_t value = (uint32_t)x;
  unsigned count = 0;
  int sign = x < 0;
  if (sign) {
    uart_putc('-');
    value = 0u - value;
  }
  do {
    digits[count++] = '0' + value % 10;
    value /= 10;
  } while (value);
  unsigned total = count;
  while (count != 0)
    uart_putc(digits[--count]);
  return total + sign;
}

int printf(const char *format, ...) {
  if (format[0] != '%' || format[1] != 'd' || format[2] != ' ' ||
      format[3] != '%' || format[4] != 'd' || format[5] != '\n' || format[6])
    return -1;

  va_list args;
  va_start(args, format);
  int left = va_arg(args, int);
  int right = va_arg(args, int);
  va_end(args);

  uint32_t row = SIGNATURE[4];
  if (row < 2) {
    SIGNATURE[2 * row] = (uint32_t)left;
    SIGNATURE[2 * row + 1] = (uint32_t)right;
  }
  SIGNATURE[4] = row + 1;
  __asm__ volatile("fence iorw, iorw" ::: "memory");

  int count = print_int(left);
  uart_putc(' ');
  count += print_int(right);
  uart_putc('\n');
  return count + 2;
}
