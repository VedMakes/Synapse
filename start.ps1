# Gets the newest SYNAPSE into the "synapse" folder of your user folder and starts it, on Windows.
# Your drivers, saved laps and own network are kept. It installs uv (https://docs.astral.sh/uv/)
# if you don't have it, which fetches the right Python and libraries for this folder only.
& {
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue' # Drawing the progress makes downloads many times slower.
  $branch = 'feature/io-game'
  $folder = if ($env:SYNAPSE_HOME) { $env:SYNAPSE_HOME } else { Join-Path $HOME 'synapse' }

  if ((Test-Path $folder) -and -not (Test-Path "$folder\tools\arena.py") -and (Get-ChildItem -Force $folder)) {
    throw "$folder holds something else. Choose another folder with SYNAPSE_HOME."
  }
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$HOME\.local\bin;$env:Path"
  }
  if (-not (Test-Path "$folder\.git")) { # A clone is updated with Git, by its owner.
    New-Item -ItemType Directory -Force $folder | Out-Null
    $download = New-TemporaryFile
    try {
      Invoke-WebRequest -UseBasicParsing "https://github.com/VedMakes/Synapse/archive/refs/heads/$branch.tar.gz" -OutFile $download
      $options = @('-xzf', "$download", '--strip-components=1', '-C', "$folder")
      if (Test-Path "$folder\participant_code\model.py") { $options += '--exclude=*/participant_code/model.py' }
      & "$env:SystemRoot\System32\tar.exe" @options # Part of Windows; other tars read C: as the name of a computer.
      if ($LASTEXITCODE -ne 0) { throw 'SYNAPSE could not be unpacked.' }
    } finally {
      Remove-Item $download
    }
  }
  Set-Location $folder
  uv run --extra live tools/play.py
}
