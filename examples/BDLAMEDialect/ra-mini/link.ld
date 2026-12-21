OUTPUT_ARCH(riscv)
ENTRY(_start)

PHDRS {
    code PT_LOAD FLAGS(5);
    constants PT_LOAD FLAGS(4);
    tables PT_LOAD FLAGS(6);
}

SECTIONS {
    .text 0x80000000 : {
        KEEP(*(.text.start))
        *(.text .text.*)
    } :code
    __rodata_load = ALIGN(LOADADDR(.text) + SIZEOF(.text), 0x1000);

    .rodata 0x00c90100 : AT(__rodata_load) {
        *(.rodata .rodata.* .srodata .srodata.*)
        __rodata_end = .;
    } :constants

    .rvm_page_tables 0x80020000 : AT(0x80020000) { *(.rvm_page_tables) } :tables

    /DISCARD/ : { *(.comment .eh_frame .note.GNU-stack) }
}
