; NYXO Windows installer (Inno Setup 6)
; Build with: ISCC.exe installer/nyxo.iss
; Requires: release/nyxo.exe (the runtime executable) staged next to this script.

#define MyAppName "NYXO"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "NYXO Project"
#define MyAppExeName "nyxo.exe"

[Setup]
AppId={{B7A2F1E3-9C4D-4A1B-8E2F-3C4D5E6F7A8B}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
OutputDir=..\release
OutputBaseFilename=nyxo-setup-{#MyAppVersion}
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
UninstallDisplayIcon={app}\{#MyAppExeName}
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop icon"; GroupDescription: "Additional icons:"
Name: "addtopath"; Description: "Add NYXO to the system PATH"; GroupDescription: "Environment:"
Name: "assocnyx"; Description: "Associate .nyx files with NYXO"; GroupDescription: "File associations:"

[Files]
Source: "..\release\nyxo.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\examples\*"; DestDir: "{app}\examples"; Flags: ignoreversion recursesubdirs
Source: "..\docs\*"; DestDir: "{app}\docs"; Flags: ignoreversion recursesubdirs skipifsourcedoesntexist

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
; .nyx file association
Root: HKCU; Subkey: "Software\Classes\.nyx"; ValueType: string; ValueName: ""; ValueData: "NyxOFile"; Flags: uninsdeletevalue; Tasks: assocnyx
Root: HKCU; Subkey: "Software\Classes\NyxOFile"; ValueType: string; ValueName: ""; ValueData: "NYXO Source File"; Flags: uninsdeletekey; Tasks: assocnyx
Root: HKCU; Subkey: "Software\Classes\NyxOFile\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"; Tasks: assocnyx
Root: HKCU; Subkey: "Software\Classes\NyxOFile\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Tasks: assocnyx

[Code]
const EnvironmentKey = 'Environment';
const PathValue = 'Path';

procedure AddPathEntry(const Entry: string);
var
  OldPath: string;
begin
  if not RegQueryStringValue(HKCU, EnvironmentKey, PathValue, OldPath) then
    OldPath := '';
  if Pos(Entry, OldPath) = 0 then
  begin
    if OldPath = '' then
      RegWriteStringValue(HKCU, EnvironmentKey, PathValue, Entry)
    else
      RegWriteStringValue(HKCU, EnvironmentKey, PathValue, OldPath + ';' + Entry);
  end;
end;

procedure RemovePathEntry(const Entry: string);
var
  OldPath, NewPath: string;
  P: Integer;
begin
  if RegQueryStringValue(HKCU, EnvironmentKey, PathValue, OldPath) then
  begin
    P := Pos(Entry, OldPath);
    if P > 0 then
    begin
      NewPath := Copy(OldPath, 1, P - 1) + Copy(OldPath, P + Length(Entry), MaxInt);
      // tidy stray separators
      while Pos(';;', NewPath) > 0 do
        StringChangeEx(NewPath, ';;', ';', True);
      RegWriteStringValue(HKCU, EnvironmentKey, PathValue, NewPath);
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    if IsTaskSelected('addtopath') then
      AddPathEntry(ExpandConstant('{app}'));
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    RemovePathEntry(ExpandConstant('{app}'));
end;

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
