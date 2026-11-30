# Windows 실행 파일(닫힌 책 아이콘 내장)과 같은 앱 ID의 바로 가기를 만든다.
# 실행: powershell -NoProfile -ExecutionPolicy Bypass -File make_shortcut.ps1 [-Dest <폴더>]
param([string]$Dest = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'moss_app.exe'
$source = Join-Path $PSScriptRoot 'moss_app_launcher.cs'
$icon = Join-Path $PSScriptRoot 'moss_app.ico'
$appId = 'nako.MossLoraTrainer'
$name = 'MOSS LoRA 학습'

$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $csc)) { throw "Windows .NET Framework C# 컴파일러가 없습니다: $csc" }

& $csc /nologo /target:winexe /optimize+ /codepage:65001 /reference:System.Windows.Forms.dll "/win32icon:$icon" "/out:$launcher" $source
if ($LASTEXITCODE -ne 0) { throw 'moss_app.exe 빌드에 실패했습니다.' }

[void][Reflection.Assembly]::Load([IO.File]::ReadAllBytes($launcher))
$lnk = Join-Path (Resolve-Path -LiteralPath $Dest).Path ($name + '.lnk')
[MossApp.ShellIntegration]::CreateShortcut($lnk, $launcher, 'MOSS-Image LoRA 학습 도구', $appId)
"실행 파일: $launcher"
"바로 가기: $lnk"
