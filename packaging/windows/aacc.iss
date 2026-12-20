; Astro Album Control Center -- the Windows installer (Inno Setup 6).
;
; Built by the release workstation from the installed folder's image (runtime\ + the app + win_start.pyw):
;   ISCC /DAppVer=0.2.0-alpha /DAppVerNum=0.2.0.0 /DSrc=<image folder> /DOut=<output folder> aacc.iss
; Add /DFast for a quick, uncompressed test build.
;
; What it does, the way Windows users know from other apps (12-20 Windows-on-ARM test, owner requirements #1-#3):
; * a normal wizard: licence, "Install for me only" (no admin) or "Install for all users" (admin), folder, progress,
;   and "Launch" on the last page; a desktop shortcut is offered;
; * Start menu: the app and "Uninstall Astro Album Control Center"; the same uninstaller sits in the install folder;
; * the library lives in %LOCALAPPDATA%\Astro Album Control Center (win_start.pyw), never in the program folder;
; * uninstall removes everything, the library included, after two warnings; a silent uninstall keeps the library
;   unless /DELETELIBRARY=yes is given;
; * an update installs over the old version in place and keeps the library.

#ifndef AppVer
  #error Pass /DAppVer=<version>, e.g. /DAppVer=0.2.0-alpha
#endif
#ifndef AppVerNum
  #define AppVerNum "0.0.0.0"
#endif
#ifndef Src
  #error Pass /DSrc=<the installed folder's image>
#endif
#ifndef Out
  #define Out "."
#endif
#define AppName "Astro Album Control Center"
#define AppMutexName "AstroAlbumControlCenter"
#define AUMID "io.github.nfikes.AstroAlbumControlCenter"
#define RepoUrl "https://github.com/nfikes/astro-album-control-center"

[Setup]
; Never change the AppId: Windows recognises updates and the uninstaller by it.
AppId={{804D0E07-1DB3-4215-BA36-EBCA4EF4843E}
AppName={#AppName}
AppVersion={#AppVer}
AppVerName={#AppName} {#AppVer}
AppPublisher={#AppName}
AppPublisherURL={#RepoUrl}
AppSupportURL={#RepoUrl}/issues
AppUpdatesURL={#RepoUrl}/releases
VersionInfoVersion={#AppVerNum}
VersionInfoProductVersion={#AppVerNum}
VersionInfoProductTextVersion={#AppVer}
VersionInfoCompany={#AppName}
VersionInfoProductName={#AppName}
VersionInfoDescription={#AppName} Setup
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
UsedUserAreasWarning=no
WizardStyle=modern
SetupIconFile={#Src}\app\web\icons\icon.ico
UninstallDisplayIcon={app}\app\web\icons\icon.ico
UninstallDisplayName={#AppName}
LicenseFile={#Src}\LICENSE
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
AppMutex={#AppMutexName}
CloseApplications=yes
OutputDir={#Out}
OutputBaseFilename=AstroAlbumControlCenter-{#AppVer}-windows-x64-setup
#ifdef Fast
Compression=none
#else
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; an update replaces the whole program, so files the new version dropped never linger
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app\src"
Type: filesandordirs; Name: "{app}\app\web"
Type: filesandordirs; Name: "{app}\app\tools"
Type: filesandordirs; Name: "{app}\app\pipeline"
Type: filesandordirs; Name: "{app}\app\defaults"
; the 0.1.0 alpha's own files (its library, if any, is moved out by win_start.pyw on the first start)
Type: files; Name: "{app}\uninstall.ps1"
Type: files; Name: "{app}\start_aacc.pyw"

[Files]
Source: "{#Src}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-s -E ""{app}\win_start.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\app\web\icons\icon.ico"; AppUserModelID: "{#AUMID}"; Comment: "Plan, process and show your astrophotography"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"; IconFilename: "{app}\app\web\icons\icon.ico"
Name: "{app}\Uninstall {#AppName}"; Filename: "{uninstallexe}"; IconFilename: "{app}\app\web\icons\icon.ico"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-s -E ""{app}\win_start.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\app\web\icons\icon.ico"; AppUserModelID: "{#AUMID}"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\pythonw.exe"; Parameters: "-s -E ""{app}\win_start.pyw"""; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent runasoriginaluser

[UninstallDelete]
; everything under the install folder, including what the app made there (compiled code caches)
Type: filesandordirs; Name: "{app}"
; a taskbar pin would point at a program that is gone
Type: files; Name: "{userappdata}\Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar\{#AppName}.lnk"

[Code]
const
  ATTR_DIR = $10;
  ATTR_LINK = $400;
  LegacyKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\AstroAlbumControlCenter';

var
  DeleteLibrary: Boolean;

function LibraryDir(): String;
begin
  Result := ExpandConstant('{localappdata}\{#AppName}');
end;

{ Files and bytes under Dir, not following junctions (app\web and app\defaults point into the program). }
procedure CountTree(const Dir: String; var Files: Integer; var Bytes: Int64);
var
  R: TFindRec;
begin
  if FindFirst(Dir + '\*', R) then
  try
    repeat
      if (R.Name <> '.') and (R.Name <> '..') and ((R.Attributes and ATTR_LINK) = 0) then
      begin
        if (R.Attributes and ATTR_DIR) <> 0 then
          CountTree(Dir + '\' + R.Name, Files, Bytes)
        else
        begin
          Files := Files + 1;
          Bytes := Bytes + Int64(R.SizeLow);
          if R.SizeHigh > 0 then
            Bytes := Bytes + Int64(R.SizeHigh) * 65536 * 65536;
        end;
      end;
    until not FindNext(R);
  finally
    FindClose(R);
  end;
end;

function SizeText(Bytes: Int64): String;
begin
  if Bytes >= 1073741824 then
    Result := Format('%.1f GB', [Bytes / 1073741824.0])
  else
    Result := Format('%.0f MB', [Bytes / 1048576.0]);
end;

procedure RemoveLegacyAlpha();
var
  Legacy: String;
begin
  { The 0.1.0 alpha (IExpress, per-user) wrote its own Apps entry and Start-menu shortcut. }
  if RegKeyExists(HKCU, LegacyKey) then
  begin
    RegDeleteKeyIncludingSubkeys(HKCU, LegacyKey);
    Legacy := ExpandConstant('{localappdata}\Programs\{#AppName}');
    if CompareText(Legacy, ExpandConstant('{app}')) <> 0 then
    begin
      DelTree(Legacy + '\runtime', True, True, True);
      DelTree(Legacy + '\app\src', True, True, True);
      DelTree(Legacy + '\app\web', True, True, True);
      DelTree(Legacy + '\app\tools', True, True, True);
      DelTree(Legacy + '\app\pipeline', True, True, True);
      DelTree(Legacy + '\app\defaults', True, True, True);
      DeleteFile(Legacy + '\launch.py');
      DeleteFile(Legacy + '\start_aacc.pyw');
      DeleteFile(Legacy + '\uninstall.ps1');
    end;
  end;
  DeleteFile(ExpandConstant('{userprograms}\{#AppName}.lnk'));
  DeleteFile(ExpandConstant('{%TEMP}\AACC_install.log'));
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    RemoveLegacyAlpha();
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpFinished then
    WizardForm.FinishedLabel.Caption :=
      'Setup has finished installing {#AppName} on your computer.' + #13#10#13#10 +
      'Your library (photos, telescope files, renders and settings) is kept in your own folder:' + #13#10 +
      LibraryDir() + #13#10#13#10 +
      'Uninstalling the app deletes that folder too, after warning you first.';
end;

function InitializeUninstall(): Boolean;
var
  Files, StashFiles: Integer;
  Bytes, StashBytes: Int64;
  Lib, Msg: String;
begin
  Result := True;
  DeleteLibrary := False;
  Lib := LibraryDir();
  if not DirExists(Lib) then
    Exit;
  if UninstallSilent() then
  begin
    { no one to warn: keep the library unless the command line asks }
    DeleteLibrary := CompareText(ExpandConstant('{param:DELETELIBRARY|no}'), 'yes') = 0;
    Exit;
  end;
  Files := 0; Bytes := 0;
  CountTree(Lib, Files, Bytes);
  StashFiles := 0; StashBytes := 0;
  CountTree(Lib + '\app\seestar_stash', StashFiles, StashBytes);
  Msg := 'Uninstalling deletes the program AND your library:' + #13#10 + Lib + #13#10#13#10 +
         Format('It holds %d files (%s)', [Files, SizeText(Bytes)]);
  if StashFiles > 0 then
    Msg := Msg + Format(', including %d raw telescope files in seestar_stash (%s)', [StashFiles, SizeText(StashBytes)]);
  Msg := Msg + '.' + #13#10#13#10 +
         'Move anything you want to keep out of that folder first, above all seestar_stash.';
  { (an Inno script line may not begin with a bracket, even here) }
  case TaskDialogMsgBox('Delete your library too?', Msg, mbConfirmation, MB_YESNOCANCEL or MB_DEFBUTTON3, ['Delete everything',
                        'Open the library folder first'], 0) of
    IDYES:
      DeleteLibrary := True;
    IDNO:
      begin
        ShellExec('open', Lib, '', '', SW_SHOWNORMAL, ewNoWait, Files);
        MsgBox('Nothing was removed. Move what you want to keep, then uninstall again.', mbInformation, MB_OK);
        Result := False;
      end;
  else
    Result := False;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Lib: String;
begin
  if (CurUninstallStep = usPostUninstall) and DeleteLibrary then
  begin
    Lib := LibraryDir();
    { the junctions first: RemoveDir takes away the link itself, never what it points at }
    RemoveDir(Lib + '\app\web');
    RemoveDir(Lib + '\app\defaults');
    DelTree(Lib, True, True, True);
    if DirExists(Lib) and not UninstallSilent() then
      MsgBox('Some files could not be removed (still in use?):' + #13#10 + Lib, mbInformation, MB_OK);
  end;
end;
