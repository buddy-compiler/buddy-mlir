.option norvc
.option norelax
.section .text.start,"ax",@progbits
.balign 4
.globl _start
.type _start,@function
_start:
    csrw mie, zero
    csrci mstatus, 8
    lla t0, trap
    csrw mtvec, t0

    /* UART, DDR, CPU SPM alias, on-chip MMIO/TCM, and SPM local aperture. */
    li t0, 0x143ff
    csrw pmpaddr0, t0
    li t0, 0x2001ffff
    csrw pmpaddr1, t0
    li t0, 0x287fff
    csrw pmpaddr2, t0
    li t0, 0x31ffff
    csrw pmpaddr3, t0
    li t0, 0x04007fff
    csrw pmpaddr4, t0
    li t0, 0xf00
    csrw 0xbc0, t0
    li t0, 0x1b1b1b1f1b
    csrw pmpcfg0, t0

    /* Same SPM Local/Global window setup as the packaged matrix firmware. */
    li t0, 0x00c10000
    sw zero, 0x0c(t0)
    li t1, 0x10000000
    sw t1, 0x10(t0)
    sw zero, 0x14(t0)
    li t1, (0x10000000 + 0x3ffff)
    sw t1, 0x18(t0)
    sw zero, 0x1c(t0)
    li t1, 0x00cc0000
    sw t1, 0x20(t0)
    sw zero, 0x24(t0)
    li t1, 0x00cc1fff
    sw t1, 0x28(t0)
    sw zero, 0x2c(t0)
    li t1, 3
    sw t1, 0x0c(t0)
    fence iorw, iorw

    /* APB UART. */
    li t0, 0x00050000
    sw zero, 0x04(t0)
    li t1, 0x83
    sw t1, 0x0c(t0)
    li t1, 4
    sw t1, 0x00(t0)
    sw zero, 0x04(t0)
    li t1, 3
    sw t1, 0x0c(t0)
    li t1, 7
    sw t1, 0x08(t0)
    fence iorw, iorw

    /* Copy the original object's absolute-address read-only data into TCM. */
    lla t0, __rodata_load
    li t1, 0x00c90100
    lui t2, %hi(__rodata_end)
    addi t2, t2, %lo(__rodata_end)
.Lcopy:
    beq t1, t2, .Lready
    lbu t3, 0(t0)
    sb t3, 0(t1)
    addi t0, t0, 1
    addi t1, t1, 1
    j .Lcopy
.Lready:
    fence iorw, iorw
    li t0, 0x6600
    csrs mstatus, t0
    li sp, 0x00a08000
    /* RVM translates the CPU's stack page to the SPM local aperture. */
    li t0, 0x8000000000080020
    csrw satp, t0
    sfence.vma
    call main
    li t0, 0x80010000
    sw a0, 0x20(t0)
    li t1, 1
    sw t1, 0x24(t0)
    fence iorw, iorw
.globl park
park:
    j park
.size _start, .-_start

/* Record a trap without using the stack. */
.balign 4
trap:
    li t0, 0x80010000
    csrr t1, mcause
    sd t1, 0x30(t0)
    csrr t1, mepc
    sd t1, 0x38(t0)
    csrr t1, mtval
    sd t1, 0x40(t0)
    fence iorw, iorw
    li t0, 0x00050000
    li t1, 84
    sw t1, 0(t0)
    fence iorw, iorw
trap_park:
    j trap_park

.section .rvm_page_tables,"a",@progbits
    .quad 0x20008401
    .zero 0x1000 - 8
    .zero 5 * 8
    .quad 0x20008801
    .zero 0x1000 - 6 * 8
    /* VA 0x00a07000 -> RVM local PA 0x10007000, level 0. */
    .zero 7 * 8
    .quad 0x04001cd7
    .zero 0x1000 - 8 * 8

.section .note.GNU-stack,"",@progbits
