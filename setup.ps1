# Entrada en Windows: localiza uv y delega en scripts/manage.py.
# Solo ASCII: Windows PowerShell 5.1 lee mal UTF-8 sin BOM.
param(
    [Parameter(Position = 0)]
    [ValidateSet("setup", "check", "index", "notebook", "app")]
    [string]$Action = "setup",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"

try {
    $Config = Get-Content -LiteralPath (Join-Path $PSScriptRoot "environment.json") -Raw |
        ConvertFrom-Json

    # uv: el del PATH; si no, el de .tools; si no, se descarga en .tools.
    $Uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty Path
    if (-not $Uv) {
        $ToolsDir = Join-Path $PSScriptRoot ".tools"
        $Uv = Join-Path $ToolsDir "uv.exe"
        if (-not (Test-Path -LiteralPath $Uv -PathType Leaf)) {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
            $Installer = Join-Path $ToolsDir "install-uv.ps1"
            Invoke-WebRequest "https://astral.sh/uv/0.13.1/install.ps1" -OutFile $Installer -UseBasicParsing
            $PreviousInstallDir = $env:UV_INSTALL_DIR
            $PreviousNoModifyPath = $env:UV_NO_MODIFY_PATH
            try {
                $env:UV_INSTALL_DIR = $ToolsDir
                $env:UV_NO_MODIFY_PATH = "1"
                & $Installer
            }
            finally {
                # Asignar $null elimina la variable si antes no existia.
                $env:UV_INSTALL_DIR = $PreviousInstallDir
                $env:UV_NO_MODIFY_PATH = $PreviousNoModifyPath
            }
            if (-not (Test-Path -LiteralPath $Uv -PathType Leaf)) {
                throw "No se pudo instalar uv: falta $Uv"
            }
        }
    }
}
catch {
    # -File ya sale con 1, pero en consola $LASTEXITCODE conservaria su valor anterior.
    [Console]::Error.WriteLine("Error: $($_.Exception.Message)")
    exit 1
}

$Manage = Join-Path $PSScriptRoot "scripts\manage.py"
# uv informa por stderr: con "Stop", redirigirlo (2>&1) abortaria el script.
$ErrorActionPreference = "Continue"
& $Uv run --no-project --python $Config.python $Manage --uv $Uv $Action.ToLowerInvariant() @ExtraArgs
exit $LASTEXITCODE
