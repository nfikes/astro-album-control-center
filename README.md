# Astro Album Control Center

**A local home for your astrophotography: album, night planning and ASIP processing.**

<p align="center">
  <a href="https://github.com/nfikes/astro-album-control-center/releases/download/v0.2.0-alpha/AstroAlbumControlCenter-0.2.0-alpha-windows-x64-setup.exe"><img src="docs/buttons/download-windows-ready.svg" alt="Download for Windows (0.2.0 alpha)" height="64"></a>
  <a href="https://github.com/nfikes/astro-album-control-center/releases/tag/v0.2.0-alpha"><img src="docs/buttons/download-macos-soon.svg" alt="macOS (0.2.0 alpha): the disk image follows on the release" height="64"></a>
  <a href="https://github.com/nfikes/astro-album-control-center/releases/download/v0.2.0-alpha/astro-album-control-center-0.2.0-alpha-linux-x86_64.tar.gz"><img src="docs/buttons/download-ubuntu-ready.svg" alt="Download for Ubuntu (0.2.0 alpha)" height="64"></a>
</p>
<!-- Each ready button points at the installer file of a named release tag (releases/download/<tag>/<file>).
     Alpha releases are marked pre-release, and "latest" skips those, so the buttons name the tag. Bump the tag on each release. -->

> **🚧 Early preview: 0.2.0 alpha.**
> Alpha installers for Windows and Ubuntu are on the [0.2.0-alpha release](https://github.com/nfikes/astro-album-control-center/releases/tag/v0.2.0-alpha) (the macOS disk image is added there from the Mac it is built on), and the
> code also runs from source ([Run from source](#run-from-source)). The Windows installer was tested on Windows 11 and
> the Ubuntu package on Ubuntu 22.04. The macOS app was built and tested on an Apple Silicon Mac running macOS 27. This page also describes what version 1.0.0 is planned
> to be, and details can still change.

Astro Album Control Center is a free desktop app for astrophotographers. It keeps your object catalogue and photos, your night planning and weather, and the ASIP processing pipeline together in a native window. The engine is Python, the interface is a web UI, and everything runs on your own computer.

The app is written for Windows, macOS and Ubuntu and talks to your machine over localhost only. There is no account and no telemetry. Nothing network-bound runs until you ask for it.

![The slideshow: the Andromeda Galaxy with its catalogue circles and information cards](docs/screenshots/07_photo_slideshow.jpg)

*Screenshots show the development build; the observing location has been replaced and obscured.*

Photographs made with this app and its ASIP pipeline are in the
[Astro Album gallery](https://nfikes.github.io/astrophotography_public/). The gallery's Image Pipeline page shows the
whole pipeline, step by step.

## Status

| Part | State |
| --- | --- |
| Development build (the one in the screenshots) | Working, on the author's own computer |
| Public version, for any telescope and any location | Early preview in this repository: installers below, or run from source |
| Installers | Windows and Ubuntu: 0.2.0 alpha ([release](https://github.com/nfikes/astro-album-control-center/releases/tag/v0.2.0-alpha)); macOS: the 0.2.0 disk image follows |
| Sample dataset, about 1 h of M 31 | Published: [m31-sample-v1](https://github.com/nfikes/astro-album-control-center/releases/tag/m31-sample-v1) |
| DSND denoiser weights | Not included yet (too large for git); ASIP skips that step |

## Download

The alpha installers are unsigned, so your browser and your system warn before the first run; [Install](#install) shows
each step. On Windows you choose "Install for me only" (no administrator rights) or "Install for all users".

| Platform | Installer | Availability | SHA-256 |
| --- | --- | --- | --- |
| Windows 10/11 (x64) | Installer `.exe` <!-- DOWNLOAD:WINDOWS --> | **0.2.0 alpha** &mdash; [AstroAlbumControlCenter-0.2.0-alpha-windows-x64-setup.exe](https://github.com/nfikes/astro-album-control-center/releases/download/v0.2.0-alpha/AstroAlbumControlCenter-0.2.0-alpha-windows-x64-setup.exe) (426 MB); install for you only or for all users; uninstall from Settings &rarr; Apps | `1e2ee00b74f4875cb69eff6cfc777d7812e853fd4960815dc710aec9bda5c164` |
| macOS 13+ (Apple Silicon) | Disk image `.dmg` <!-- DOWNLOAD:MACOS --> | **0.2.0 alpha, coming** &mdash; `Astro-Album-Control-Center-0.2.0-alpha-arm64.dmg` (about 590 MB) is added to the [release](https://github.com/nfikes/astro-album-control-center/releases/tag/v0.2.0-alpha) from the Mac it is built on; open it and drag the app folder to Applications; [first launch](#macos) needs one click in System Settings; uninstall with the uninstaller in the app's folder | in the release's `.dmg.sha256` |
| Ubuntu 22.04+ (x86_64) | Archive `.tar.gz` <!-- DOWNLOAD:LINUX --> | **0.2.0 alpha** &mdash; [astro-album-control-center-0.2.0-alpha-linux-x86_64.tar.gz](https://github.com/nfikes/astro-album-control-center/releases/download/v0.2.0-alpha/astro-album-control-center-0.2.0-alpha-linux-x86_64.tar.gz) (633 MB); unpack, run `./install.sh`, then start `aacc` (it opens in your browser) | `504d8ea5aaf06489290861ac211c70a43f1510e2cfd8030f4cf698ae4ae58f86` |

Each file's SHA-256 checksum is in the table above and in `SHA256SUMS.txt` on the release page. Check it before you run an installer.

## Features

The sections below describe version 1.0.0, with screenshots from the development build.

The app has no default telescope and no default location. Until you pick a scope profile and type a location, screens show honest "set this first" states instead of made-up scores.

### Album

The album is the home for your work. A catalogue covers Messier and NGC/IC objects, the planets and the Moon, with search, filters and sort. Each object gets photo cards for the photos you keep of it.

The slideshow shows a photo in raw, processed or compare mode, with in-frame callouts and close-ups where you want to look closer. A headline bar across the top keeps storage use, hours of data and severe-weather alerts in view.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/01_album_home.jpg" alt="Home screen with headline bar, place, time, Day Score and forecast map" width="100%"><br><em>Home: headline bar, place and time, Day Score and forecast map.</em></td>
<td width="50%"><img src="docs/screenshots/06_search.jpg" alt="Catalogue search with photo cards" width="100%"><br><em>Catalogue search: object cards with the photos you keep of each.</em></td>
</tr>
</table>

### Plan your night

Planning starts with the weather: current conditions, a Day Score for imaging, a cloud map and severe-weather alerts. You save the places you use, and you set the Bortle class yourself. Local horizon and obstruction profiles describe what your observing spot actually allows, rather than assuming a clear view in every direction.

Tonight's Best ranks targets for your scope, sky and horizon. The night planner goes further and offers filter advice, for example which nights suit a UV/IR-cut filter and which suit a light-pollution filter. The integration planner suggests where more hours would help most. Notifications are built in.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/02_tonights_best.jpg" alt="Tonight's Best" width="100%"><br><em>Tonight's Best: targets ranked for your scope, sky and horizon.</em></td>
<td width="50%"><img src="docs/screenshots/03_weather_day_score.jpg" alt="Weather and Day Score" width="100%"><br><em>Weather and the Day Score for imaging.</em></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/screenshots/04_cloud_map.jpg" alt="Cloud map" width="100%"><br><em>Cloud map; map detail is blurred for privacy, and the clouds are simulated for this demo.</em></td>
<td width="50%"><img src="docs/screenshots/05_local_horizon.jpg" alt="Local horizon with the demo obstruction profile" width="100%"><br><em>The local horizon with the made-up demo obstruction profile: red blocks rise from the horizon where a roof, a hedge, a tree and an apartment block hide the sky.</em></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/screenshots/08_plan.jpg" alt="Night planner, filter advice and integration planner" width="100%"><br><em>Plan: night planner, filter advice and integration planner.</em></td>
<td width="50%"><em>Filter advice points out which nights suit which filter. The integration planner shows where extra hours would add the most.</em></td>
</tr>
</table>

### Process your data with ASIP

ASIP is the Adaptive Starloom Image Pipeline, and it runs on your own data. System Actions walk a project through the chain: import -> inventory -> condition (stack + process) -> review -> album. Each step hands its result to the next, so you can see where a night's data has got to.

Importers cover a Seestar USB drive (with an optional profile), NINA folders and plain FITS folders.

![System Actions: import, inventory, condition, review](docs/screenshots/14_system_actions.jpg)

*System Actions: import, inventory, condition and review.*

#### ASIP 3.0.0 ships locked

The app ships ASIP locked at a pinned version, ASIP 3.0.0. That copy is view-only. Every render records the exact version that produced it, so a result can always be traced back to the pipeline that made it. To change anything, you duplicate the pipeline and edit your own copy; the original stays as it shipped.

A locked raw-stack pipeline ships too: stack, colour calibration and display stretch.

#### Filter split, dual-band and signatures

Where your data has both filters, filter split and dual-band handling deal with them. You can add an optional signature or watermark of your own, or none at all.

### Pipelines editor

The Pipelines editor shows ASIP as a node graph. A node palette holds the available nodes, and you wire them together to build a pipeline. Selecting a node opens its inspector, and the node manual and glossary explain what each one does. Pipeline compare shows a before and after, and the renders browser keeps the outputs together. User pipelines are yours to build and keep.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/09_pipelines_asip3.jpg" alt="Pipelines editor showing the locked ASIP 3.0.0 graph" width="100%"><br><em>The Pipelines editor showing the locked ASIP 3.0.0 graph.</em></td>
<td width="50%"><img src="docs/screenshots/10_node_inspector.jpg" alt="A node inspector" width="100%"><br><em>A node's inspector in the Pipelines editor.</em></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/screenshots/11_node_manual.jpg" alt="Node manual" width="100%"><br><em>The node manual.</em></td>
<td width="50%"><img src="docs/screenshots/12_pipeline_compare.jpg" alt="Pipeline compare" width="100%"><br><em>Pipeline compare, before and after.</em></td>
</tr>
</table>

<table>
<tr>
<td width="60%"><img src="docs/screenshots/13_renders_browser.jpg" alt="Renders browser" width="100%"><br><em>The renders browser.</em></td>
<td width="40%"><em>Renders from your pipelines stay in one browser, so you can compare versions of the same data.</em></td>
</tr>
</table>

### Collection and storage

Collection inventory lists what you have. A storage cap keeps the library within the space you allow, with warnings as it fills and a storage report. Regenerable scratch can be reclaimed safely. State backup and reset let you keep or clear the app's own state.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/17_inventory.jpg" alt="Collection inventory" width="100%"><br><em>Collection inventory.</em></td>
<td width="50%"><img src="docs/screenshots/16_settings_system.jpg" alt="Settings: system and storage cap" width="100%"><br><em>Settings: system and storage cap.</em></td>
</tr>
</table>

### Settings

Settings cover display, sky and location, system, the manual, and about, where the credits live.

![Settings: display](docs/screenshots/15_settings_display.jpg)

*Settings: display.*

### Science (preview)

The Science drawer exists in the app today, but the science tools behind it are a later phase. Treat what you see there as a preview.

![Science drawer, later-phase preview](docs/screenshots/18_science.jpg)

*Science drawer, a later-phase preview.*

## Requirements

| Platform | Requirement |
| --- | --- |
| Windows | Windows 10 or 11, x64. Installer, unsigned in v1. |
| macOS | macOS 13 Ventura or newer, Apple Silicon (the BM3D denoise step needs macOS 14). A drag-to-Applications `.dmg` with a native app; not notarized, so the first launch needs Open Anyway. |
| Ubuntu | Ubuntu 22.04 or newer, x86_64. `.tar.gz` with a per-user install script (no sudo); opens in your web browser. |

A CPU is enough to run the app. GPU acceleration is optional, and only where GraXpert or StarNet support it.

The app uses four free external tools. It detects them, shows their versions and opens their download pages, but it does not bundle them and never installs them silently. You install them yourself from their official pages:

| Tool | Where to get it |
| --- | --- |
| Siril 1.4 | <https://siril.org> |
| GraXpert | <https://www.graxpert.com> |
| StarNet2 command-line tool | <https://www.starnetastro.com> |
| ASTAP with its star database | <https://www.hnsky.org/astap.htm> |

Colour calibration uses the Gaia DR3 SPCC catalogue through Siril. It is about 21 GB once downloaded.

Skipping the tools is fine: the app then works in album-only mode.

## Run from source

This is the way to try the app today.

1. Install [Python](https://www.python.org/downloads/) 3.13 (the tested version) and [Git](https://git-scm.com).
2. Get the code and the Python packages:

   ```
   git clone https://github.com/nfikes/astro-album-control-center.git
   cd astro-album-control-center
   python -m pip install -r requirements.txt
   ```

   For an NVIDIA GPU, install PyTorch's CUDA build from [pytorch.org](https://pytorch.org) instead of the plain `torch`.
3. Start it:
   - **Windows:** double-click `Start AACC.bat`.
   - **macOS:** double-click `start_aacc.command` (the first time, right-click it and choose Open).
   - **Ubuntu:** run `./start_aacc.sh`.

   The app opens in its own window on port 8790 (in your browser if `pywebview` is missing). Closing the window stops it.
4. Install the external tools from [Requirements](#requirements) when you want to process data; the album and the
   planner work without them.

The first start copies the starting data from `app/defaults/` into `app/data/` and `app/photos/`. After that, those two
folders are yours: `git pull` never touches them.

### Try the M 31 sample

The album already holds one finished photo: an ASIP 3 render of the Andromeda Galaxy, made from the sample's own subs.
To process those subs yourself:

1. Download every zip from the [m31-sample-v1 release](https://github.com/nfikes/astro-album-control-center/releases/tag/m31-sample-v1)
   (about 2.2 GB in all) and unpack them.
2. Copy the `.fit` files from every `targets/M 31/captures/<night>/lights/` folder (180 in all) into
   `app/seestar_stash/M 31_sub/` (make the folder; the name must match exactly).
3. Restart the app. M 31 now has its subs, and the Pipelines editor can run ASIP on them.

### Known limits of the preview

- Tested on Windows 11, on Ubuntu 22.04, and (the 0.2.0 alpha app) on an Apple Silicon Mac.
- The DSND denoiser's weights are not included (they are too large for git). ASIP runs without that step and the
  render's record says so.
- Run from source, your library lives inside `app/`; the Windows installer keeps it in
  `%LOCALAPPDATA%\Astro Album Control Center\app\`. The separate library folder in
  [folder_structure](folder_structure/README.md) comes later.

## Install

The 0.2.0 alpha packages are on the [0.2.0-alpha release](https://github.com/nfikes/astro-album-control-center/releases/tag/v0.2.0-alpha) (the first alpha is on [0.1.0-alpha](https://github.com/nfikes/astro-album-control-center/releases/tag/v0.1.0-alpha)). Each brings its own Python; the steps for each system are below.

### Windows

Windows 10 or 11, x64. Windows on ARM runs it through Windows' own x64 emulation.

1. **Download** the `-windows-x64-setup.exe` from the table above. The installer is new and unsigned, so Microsoft
   Edge may hold it back: open Downloads (Ctrl+J), point at the file, click **...** (More actions), then **Keep**,
   then **Show more** and **Keep anyway**. Chrome and Firefox warn in a similar way. To check the file, compare
   `Get-FileHash <file> -Algorithm SHA256` in PowerShell with the SHA-256 in the table.
2. **Run it.** If Windows says "Windows protected your PC", click **More info**, then **Run anyway**.
3. **Choose who it is for.** "Install for me only" needs no administrator rights and goes to
   `%LOCALAPPDATA%\Programs`. "Install for all users" goes to Program Files and asks for administrator rights. Then
   come the licence, the folder, an optional desktop shortcut, and **Launch** on the last page.
4. **Start it** from the Start menu. It opens in its own window; right-click its taskbar button and choose
   **Pin to taskbar** to keep it there.

**Your library** (photos, raw telescope files, renders, settings and logs) lives in
`%LOCALAPPDATA%\Astro Album Control Center`, never in the program folder. To update, run a newer installer over the
old one: the library stays.

**Uninstall** from Settings -> Apps -> Installed apps, from **Uninstall Astro Album Control Center** in the Start menu,
or from the same shortcut in the install folder. It removes the program **and your library**, after two warnings that
show how much the library holds and offer to open it first. Move anything you want to keep before you confirm, above
all `app\seestar_stash`, your raw telescope files. A silent uninstall (`/SILENT`) keeps the library unless you add
`/DELETELIBRARY=yes`.

### macOS

Apple Silicon Macs, macOS 13 or newer.

1. Download `Astro-Album-Control-Center-0.2.0-alpha-arm64.dmg` from the [0.2.0-alpha release](https://github.com/nfikes/astro-album-control-center/releases/tag/v0.2.0-alpha) (about 590 MB; it is added there from the Mac it is built on). Its SHA-256 is in the table above; to check it, run `shasum -a 256 ~/Downloads/Astro-Album-Control-Center-0.2.0-alpha-arm64.dmg` in Terminal.
2. Open the DMG. In the window that appears, drag the **Astro Album Control Center** folder onto **Applications**, then eject the disk image.
3. Open **Astro Album Control Center** from Launchpad, Spotlight or the Applications folder.

**First launch.** The app is free and not notarized by Apple, so the first time macOS shows:
*"Apple could not verify "Astro Album Control Center" is free of malware that may harm your Mac or compromise your privacy."*
Click **Done**. Do **not** click *Move to Trash*: that throws the app away. Then open **System Settings → Privacy & Security**,
scroll down to the message that Astro Album Control Center was blocked, click **Open Anyway** and confirm with your password.
From then on it opens normally. (Right-click → Open no longer skips this on macOS 15 and later.)

The app opens in its own window with a start-up screen, and you can keep it in the Dock like any other app.

**Your data** (library, raw captures, renders, settings, logs) lives in `~/Library/Application Support/Astro Album Control Center/`,
outside the app, so replacing the app with a newer version keeps it.

**Uninstall.** Open the `Astro Album Control Center` folder in Applications and run **Uninstall Astro Album Control Center**
(the first time it also needs Open Anyway, as above). It warns you twice, then deletes the app **and all of its data**, leaving
nothing behind. To keep anything, click **Show My Data** in the first warning and move what you want somewhere else first.

<details><summary>Troubleshooting</summary>

- *"…is damaged and can't be opened"*: the download was incomplete or altered. Delete it and download again; check the SHA-256.
- *No Open Anyway button*: open the app once first (and click Done); the button appears for about an hour afterwards.
- Advanced, only if you trust the download: `xattr -dr com.apple.quarantine "/Applications/Astro Album Control Center"` skips the check.
- Start-up problems are logged in `~/Library/Application Support/Astro Album Control Center/launcher.log` and `server.log`.

</details>

### Ubuntu

Ubuntu 22.04 or newer on x86_64. Download the `.tar.gz`, unpack it, run `./install.sh` from the unpacked folder (no sudo) and start `aacc`; it opens in your browser. Tested on Ubuntu 22.04.

## First run

This is the plan for version 1.0.0. The first-run wizard has six steps, and every one of them can be skipped.

1. **Welcome and privacy.** What the app is and how it treats your data.
2. **Telescope or camera.** Pick a smart telescope, a camera plus scope, or a DSLR and lens, or choose "set up later". Nothing is preselected.
3. **Location.** Type it manually. It is not set by default.
4. **Library folder and storage cap.** Choose where the library lives and how much space it may use.
5. **Tools.** The app detects Siril, GraXpert, StarNet2 and ASTAP, shows their versions and opens their download pages. It never installs them silently. Skip this and the app runs in album-only mode.
6. **Optional sample data.** Offered at the end, and skipped by default.

### Scope profiles

Profiles are starting points, and every field in them can be edited. Pixel scale and field of view are computed from the profile.

| Profile | Notes |
| --- | --- |
| Seestar S30 | Smart telescope. |
| Seestar S30 Pro | Smart telescope. |
| Seestar S50 | Smart telescope. |
| Dwarf 3 | Smart telescope. |
| 12-inch SCT with ASI585MC Pro | Camera and scope. |
| Generic one-shot-colour camera + any scope | Camera and scope. |
| DSLR/mirrorless + lens | Camera and lens. |
| Set up later | Decide another time. |

Mono cameras with filter wheels are not part of v1. Mono support is on the roadmap.

## Where your files live

The app uses two folders: the program, which every update replaces, and your library (`Pictures/AstroAlbum` unless
you choose another place in step 4). Your library holds everything that is yours: raw subs sorted by target and
night, stacks, every render with a record of how it was made, the review queue, the album, your settings and logs. It
is the one folder to back up. The full map, with a "where do I find…" table, is in
[folder_structure/README.md](folder_structure/README.md).

In the source preview everything of yours is inside `app/`: raw subs in `app/seestar_stash/`, stacks in `app/siril/`,
renders in `app/renders/`, the review queue in `app/shipping_review/`, the album in `app/photos/`, and your settings
in `app/data/`. Settings → Folders opens each of them. `.gitignore` keeps all of it out of git. With the Windows
installer, that `app/` folder is `%LOCALAPPDATA%\Astro Album Control Center\app\`.

## Privacy

The app is localhost only. There is no account and no telemetry, and nothing network-bound runs before you ask for it.

Weather, map tiles and ephemerides are fetched from their services only when you use those features, and only for the location you typed. There is no automatic geolocation and no default location. The app also has no default telescope: it waits for you to choose a profile.

Running from source, your location and obstruction profiles are saved in `app/data/`, which git ignores. Don't
force-add that folder to a commit or a fork.

## Roadmap

These features are planned for later phases. They are not part of v1.

- Science tools: transits, light curves and reports.
- Transit timelapse.
- Geostationary-belt and satellite-trail warnings.
- Mosaics and wide-field tools.
- Calibration frames (darks, flats and bias) for non-smart scopes.
- Telescope offload with verification.
- ASIAIR import.
- In-app updates from GitHub Releases, with checksums.
- A scrubbed diagnostics bundle for bug reports.
- The M 31 sample offered inside the first run (today it is a manual download, see [Try the M 31 sample](#try-the-m-31-sample)).
- The DSND denoiser's weights as a download.
- Mono support.

## Credits and licences

ASIP runs and credits [Siril](https://siril.org), [ASTAP](https://www.hnsky.org/astap.htm), [GraXpert](https://www.graxpert.com), [StarNet](https://www.starnetastro.com), [Gaia DR3 (ESA/Gaia/DPAC)](https://cosmos.esa.int), [Astropy](https://www.astropy.org), [NumPy](https://numpy.org), [OpenCV](https://opencv.org) and [PyTorch](https://pytorch.org).

Data and services:

- [OpenNGC](https://github.com/mattiaverga/openngc), licensed CC BY-SA 4.0 ([licence](https://creativecommons.org/licenses/by-sa/4.0/)).
- [IAU Catalog of Star Names](https://www.iau.org), licensed CC BY 4.0 ([licence](https://creativecommons.org/licenses/by/4.0/)).
- Weather data by [Open-Meteo.com](https://open-meteo.com), licensed CC BY 4.0 ([licence](https://creativecommons.org/licenses/by/4.0/)).
- Backup weather data from [MET Norway](https://api.met.no), licensed NLOD 2.0 and CC BY 4.0.
- [NASA/JPL Horizons](https://ssd.jpl.nasa.gov/horizons/).
- [Leaflet](https://leafletjs.com).
- Map tiles by [Esri](https://www.esri.com) and [CARTO](https://carto.com).

### Licence

- **Code:** [Apache License 2.0](LICENSE). Copyright 2026 Nathan Fikes.
- **Documentation** (this README and the text in `docs/` and `folder_structure/`):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Screenshots and the astrophotographs shown in them:**
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), credit Nathan Fikes.
- **The M 31 sample dataset and the starter sky dome tiles:** CC BY-NC 4.0, credit Nathan Fikes.
- Third-party tools, libraries and data keep their own licences (see Credits above). The app does not bundle Siril,
  GraXpert, StarNet2 or ASTAP.

## Feedback

Bug reports on the source preview, ideas and feature requests are welcome on [GitHub Issues](https://github.com/nfikes/astro-album-control-center/issues).

## Data provided by

- **Sky dome tiles:** Nathan Fikes. The starter sky the app installs with is made from his own plate-solved frames.
- **M 31 FITS files:** Nathan Fikes. The 180 subs of the Andromeda Galaxy sample
  ([release](https://github.com/nfikes/astro-album-control-center/releases/tag/m31-sample-v1)) are from his telescope.
