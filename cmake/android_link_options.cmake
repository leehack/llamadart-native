if (ANDROID)
    # Match the published RELA format. Pre-Android 9 linkers ignore RELR.
    add_link_options("LINKER:--pack-dyn-relocs=none")
endif()
