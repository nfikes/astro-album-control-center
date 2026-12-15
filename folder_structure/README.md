# Where the app keeps things

Astro Album Control Center uses two folders on your computer. This is how most astronomy software is organised
(N.I.N.A., Siril, KStars and Stellarium all keep the program apart from your data): an update can replace the program
without touching your data, and your data can live on whichever drive has room.

| Folder | What it is | Who writes it | Windows | macOS | Ubuntu |
|---|---|---|---|---|---|
| `aacc_program/` | The app itself | The installer; every update replaces it | `%LOCALAPPDATA%\Programs\AstroAlbumControlCenter\` | `/Applications/Astro Album Control Center.app` | `/opt/astro-album-control-center/` |
| `aacc_appdata/` | **Everything that is yours** | The app, when you press its buttons | `%USERPROFILE%\Pictures\AstroAlbum\` | `~/Pictures/AstroAlbum/` | `~/Pictures/AstroAlbum/` |

You choose where `aacc_appdata` lives in the first-run wizard (step 4). The only thing the app writes outside it is one
small file remembering where it is:

- Windows: `%APPDATA%\AstroAlbumControlCenter\library.json`
- macOS: `~/Library/Application Support/AstroAlbumControlCenter/library.json`
- Ubuntu: `~/.config/astro-album-control-center/library.json`

Siril, GraXpert, StarNet2 and ASTAP install into their own folders, with their own installers. The app only remembers
where they are (`settings/tools.json`). Siril's Gaia colour catalogue stays where Siril keeps it.

## aacc_appdata, in the order the buttons use it

```
aacc_appdata/
├── inbox/                              1  Deposit / Import copies new files here, byte-checked
│   └── 2026-12-07 Seestar S30 Pro/        one import, by date and source
├── targets/                            2  Categorize sorts the inbox into one folder per target
│   └── M 31/
│       ├── target.json                    framing pin, chosen pipeline, notes
│       ├── captures/
│       │   ├── 2026-09-18/                one night, named by the evening's date
│       │   │   └── lights/                raw subs, never edited (4 sample subs included)
│       │   ├── 2026-11-30/
│       │   │   └── lights/                the sample's 68 subs unpack here (release download)
│       │   └── 2026-12-01/
│       │       ├── lights/                the sample's 108 subs unpack here (release download)
│       │       └── flats/                 only if your scope needs them
│       ├── work/                       3  Condition works on the raw data here (Siril's scratch, cleared after)
│       ├── stack/                         the master stack + subs.json (what is in it)
│       └── renders/                       every pipeline run, never overwritten
│           └── 2026-12-08_2140 ASIP 3.0.0/
│               ├── M 31.jpg
│               ├── render.json            the pipeline version and every setting used
│               └── stages/                one picture per pipeline step
├── calibration/                           reusable darks / biases / dark flats per camera (later phase)
├── shipping_review/                    4  renders waiting for your verdict
│   ├── review/                            new renders land here
│   ├── confirm/                           approved; Ship to album takes them from here
│   └── deny/                              rejected, with your reason
├── album_photos/                       5  the Album; only Ship to album writes here
│   └── M 31/
├── exports/                               full-resolution copies you exported to share
├── pipelines/                             your own pipelines (ASIP copies you edited)
├── settings/
│   ├── settings.json                      display, units, notifications, storage cap
│   ├── tools.json                         where Siril, GraXpert, StarNet2 and ASTAP are installed
│   ├── equipment/                         telescope and camera profiles
│   └── sites/                             observing places and horizon profiles
├── data/                                  what the app knows about your collection
│   ├── inventory/                         every sub by target, filter and night
│   ├── plans/                             night plans and shot lists
│   └── weather/                           Day Score history
├── backups/                               automatic copies of settings/ and data/
├── logs/                                  one log per button press
└── cache/                                 safe to delete; rebuilt automatically
```

## aacc_program

```
aacc_program/
├── src/
│   ├── api/                 the local server the app's window talks to (this computer only)
│   ├── ui/                  the app's screens
│   ├── pipeline/
│   │   ├── asip2/           ASIP 2.0.0, locked (view only)
│   │   └── asip3/           ASIP 3.0.0, locked (view only)
│   └── tools/               importers, stacking, plate solving, measurements
├── catalogues/              OpenNGC, IAU star names, Moon and planets
├── acknowledgements/        credits and every third-party licence
└── runtime/                 the bundled Python and libraries
```

Never save anything into `aacc_program`; an update replaces it whole. Uninstalling removes it and leaves
`aacc_appdata` alone.

## Where do I find…

| I want | Look in |
|---|---|
| The finished photo of a target | `album_photos/<target>/` |
| How a photo was made (every setting) | `render.json` in `targets/<target>/renders/<run>/` |
| The picture after each pipeline step | `targets/<target>/renders/<run>/stages/` |
| My raw subs | `targets/<target>/captures/<night>/lights/` |
| Where the raw data is worked on | `targets/<target>/work/` (while Condition runs) |
| Which subs are in a stack | `targets/<target>/stack/subs.json` |
| Renders I have not judged yet | `shipping_review/review/` |
| My telescope and camera profiles | `settings/equipment/` |
| My locations and horizons | `settings/sites/` |
| My edited pipelines | `pipelines/` |
| The locked ASIP pipelines | `aacc_program/src/pipeline/` |
| Why a button went red | `logs/` |
| Credits and licences | `aacc_program/acknowledgements/` |

## Rules

| Folder | Changed by | Delete by hand? | Counts toward the storage cap | Back it up |
|---|---|---|---|---|
| `inbox/` | Deposit, Import | No; Categorize empties it | Yes | No |
| `targets/*/captures/`, `calibration/` | Categorize | No: this is your raw data | Yes | **Yes** |
| `targets/*/stack/`, `targets/*/renders/` | Condition | Old renders, yes | Yes | Yes |
| `shipping_review/` | Condition and your verdicts | `deny/`, yes | Yes | Yes |
| `album_photos/` | Ship to album only | No; remove photos in the app | Yes | **Yes** |
| `exports/` | You | Yes | Yes | Optional |
| `pipelines/`, `settings/`, `data/` | The app | No; change them in the app | Yes | **Yes** |
| `backups/` | The app | Old ones, yes | No | No |
| `targets/*/work/` | Condition (scratch) | Yes; cleared after each run | No | No |
| `logs/`, `cache/` | The app | Yes | No | No |

The storage cap (Settings → System) counts only data that cannot be made again. When it is reached, Deposit
leaves new subs on the telescope rather than deleting anything.
