/*
 * Astro Album Control Center: the .app's main executable (Contents/MacOS/Astro Album Control Center).
 *
 * Why a compiled launcher rather than a shell script: macOS decides an app's identity (Dock name and icon,
 * "Keep in Dock", the menu bar name) from the executable the process is running. A shell script that execs
 * Resources/runtime/bin/python3 turns the process into a bare "python3", so the Dock shows a second
 * anonymous icon and "Keep in Dock" pins python3 rather than the app. This launcher stays the process: it
 * embeds the bundled CPython (Resources/runtime/lib/libpython3.13.dylib) and runs Resources/mac_start.py.
 *
 * The interpreter is configured as `python3 -s -E -B`, plus `isolated`-style path handling: no PYTHON*
 * environment variables, no user site-packages, never writes bytecode (the bundle is signed). sys.executable
 * is the bundled python3, so subprocesses the app starts (the server, pipeline steps) use the real interpreter.
 */
#include <Python.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(PyConfig *config, PyStatus status) {
    PyConfig_Clear(config);
    Py_ExitStatusException(status);
}

int main(int argc, char **argv) {
    char raw[PATH_MAX], exe[PATH_MAX];
    uint32_t size = sizeof raw;
    if (_NSGetExecutablePath(raw, &size) != 0 || realpath(raw, exe) == NULL) {
        fprintf(stderr, "Astro Album Control Center: cannot find its own executable\n");
        return 1;
    }
    /* exe = .../X.app/Contents/MacOS/<name>  ->  res = .../X.app/Contents/Resources */
    char res[PATH_MAX];
    strlcpy(res, exe, sizeof res);
    for (int i = 0; i < 2; i++) {
        char *slash = strrchr(res, '/');
        if (!slash) { fprintf(stderr, "Astro Album Control Center: bad bundle path\n"); return 1; }
        *slash = '\0';
    }
    strlcat(res, "/Resources", sizeof res);

    char home[PATH_MAX], python[PATH_MAX], script[PATH_MAX];
    snprintf(home, sizeof home, "%s/runtime", res);
    snprintf(python, sizeof python, "%s/runtime/bin/python3", res);
    snprintf(script, sizeof script, "%s/mac_start.py", res);

    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.use_environment = 0;        /* -E */
    config.user_site_directory = 0;    /* -s */
    config.write_bytecode = 0;         /* -B: never write .pyc into the signed bundle */
    config.parse_argv = 0;
    config.install_signal_handlers = 1;

    status = PyConfig_SetBytesString(&config, &config.home, home);
    if (PyStatus_Exception(status)) fail(&config, status);
    status = PyConfig_SetBytesString(&config, &config.executable, python);
    if (PyStatus_Exception(status)) fail(&config, status);
    status = PyConfig_SetBytesString(&config, &config.program_name, python);
    if (PyStatus_Exception(status)) fail(&config, status);
    status = PyConfig_SetBytesString(&config, &config.run_filename, script);
    if (PyStatus_Exception(status)) fail(&config, status);

    /* sys.argv = [mac_start.py, <args from Finder/Terminal>...]; drop the legacy -psn_ argument */
    char **args = calloc((size_t)argc + 1, sizeof *args);
    int n = 0;
    args[n++] = script;
    for (int i = 1; i < argc; i++)
        if (strncmp(argv[i], "-psn_", 5) != 0) args[n++] = argv[i];
    status = PyConfig_SetBytesArgv(&config, n, args);
    free(args);
    if (PyStatus_Exception(status)) fail(&config, status);

    status = Py_InitializeFromConfig(&config);
    if (PyStatus_Exception(status)) fail(&config, status);
    PyConfig_Clear(&config);
    return Py_RunMain();
}
