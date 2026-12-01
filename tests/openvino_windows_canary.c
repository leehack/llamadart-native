#include <windows.h>
#include <stdio.h>
#include <stdlib.h>

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved) {
    (void) instance;
    (void) reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        const char * marker = getenv("LLAMADART_CANARY_MARKER");
        FILE * file = marker ? fopen(marker, "a") : NULL;
        if (file) {
            fclose(file);
        }
    }
    return TRUE;
}
