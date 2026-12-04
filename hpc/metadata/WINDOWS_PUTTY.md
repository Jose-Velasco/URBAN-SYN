# WSL → Windows/PSCP → SJSU HPC/PuTTY

Use WSL for local Docker/packaging, **PSCP (PuTTY Secure Copy)** from a Windows
terminal for uploads/downloads, and the **PuTTY SSH window** for HPC commands.
Keep the source project in WSL; a Windows checkout is not needed.

An open PuTTY SSH window runs commands on HPC. It cannot read files at your
local `C:\Users\...` path. Run the `pscp.exe` upload commands below in a separate
**Windows PowerShell or Command Prompt window**, while leaving PuTTY open.

| Location | What belongs there |
| --- | --- |
| WSL: `/home/jessicalieu/classes/URBAN-SYN` | Source project; build and package here |
| Windows: `C:\Users\YOUR_WINDOWS_USERNAME\Downloads` | Copies of the two archives to upload |
| HPC: `~/URBAN-SYN` | Uploaded archives, extracted code/data, and job outputs |

`YOUR_WINDOWS_USERNAME` means the folder name under Windows `C:\Users`; it
can differ from your WSL username. Each command block below names the terminal
where it should run. PuTTY commands run on HPC, not on your Windows computer.

## 1. WSL: build and save the container

Start Docker Desktop with WSL integration enabled. In your WSL terminal:

```bash
cd /home/jessicalieu/classes/URBAN-SYN
docker version
docker build -f fmm_scripts/diffrntraj_version/Dockerfile \
  -t urban-syn-metadata:latest fmm_scripts/diffrntraj_version
docker save -o metadata-image.tar urban-syn-metadata:latest
```

This uses the existing FMM/PyTorch image definition. It bypasses the shared
Compose file's `Dockerfile`/`dockerfile` casing mismatch.

## 2. WSL: package the required code and data

Still in the repository root, run:

```bash
tar --exclude='__pycache__' --exclude='*.sif' -czf metadata-project.tar.gz \
  src/urban_syn hpc/metadata \
  fmm_scripts/config fmm_scripts/urban_syn_extension \
  fmm_scripts/utils.py fmm_scripts/prepare_fmm_gps.py \
  fmm_scripts/split_fmm_matches.py \
  fmm_scripts/data fmm_scripts/outputs \
  data/split_by_user \
  data/output/weather_enrichment.parquet \
  data/output/stops.parquet data/output/enriched_occasional.parquet \
  baselines/diffusion/diff_rntraj/repo/build_graph_nyc.py \
  baselines/diffusion/diff_rntraj/repo/train_road_embed.py \
  baselines/diffusion/diff_rntraj/repo/common/spatial_func.py
```

The archive includes the new, currently uncommitted code and gitignored data.
The two files to upload are `metadata-project.tar.gz` and `metadata-image.tar`.
The Docker archive contains installed software; the project archive contains
your code and data. Upload both.

### Find your Windows Downloads folder

On Windows, open **PowerShell** and run:

```powershell
$WindowsDownloads = Join-Path $env:USERPROFILE 'Downloads'
$WindowsDownloads
explorer.exe "$WindowsDownloads"
```

For example, if it prints `C:\Users\Jessica\Downloads`, the equivalent WSL
path is `/mnt/c/Users/Jessica/Downloads`. The commands open the local Downloads
folder in File Explorer. You can also paste `%USERPROFILE%\Downloads` into
File Explorer's address bar. If Downloads was moved to another location, use
its actual path from **Downloads → Properties → Location** instead.

### Option A: copy from WSL with `cp` (recommended)

Back in your **WSL terminal**, replace `YOUR_WINDOWS_USERNAME`, then run:

```bash
cd /home/jessicalieu/classes/URBAN-SYN
WINDOWS_DOWNLOADS="/mnt/c/Users/YOUR_WINDOWS_USERNAME/Downloads"
ls -ld "$WINDOWS_DOWNLOADS"
cp -v metadata-image.tar metadata-project.tar.gz "$WINDOWS_DOWNLOADS/"
ls -lh "$WINDOWS_DOWNLOADS/metadata-image.tar" "$WINDOWS_DOWNLOADS/metadata-project.tar.gz"
```

This copies the archives into Windows Downloads and keeps the WSL originals.
If your Downloads location is different, convert that Windows path in WSL:

```bash
wslpath -u 'D:\YourFolder\Downloads'
```

Use the printed Linux path as `WINDOWS_DOWNLOADS` before running `cp`.

For future builds, you can save archives directly into Downloads instead of
copying them afterward. In WSL, after setting `WINDOWS_DOWNLOADS` as above:

```bash
docker save -o "$WINDOWS_DOWNLOADS/metadata-image.tar" urban-syn-metadata:latest
```

For the project archive, change only `-czf metadata-project.tar.gz` in the
packaging command to `-czf "$WINDOWS_DOWNLOADS/metadata-project.tar.gz"`.
Keep its list of input files unchanged.

### Option B: copy using Windows PowerShell

Use this instead of Option A. Start WSL, then in **Windows PowerShell** run:

```powershell
wsl.exe --list --quiet
```

Set `$Distro` to the exact distribution name printed above (for example,
`Ubuntu` or `Ubuntu-24.04`), then run:

```powershell
$Distro = 'Ubuntu'  # Replace with your actual WSL distribution name
$WslProject = "\\wsl.localhost\$Distro\home\jessicalieu\classes\URBAN-SYN"
$WindowsDownloads = Join-Path $env:USERPROFILE 'Downloads'
Copy-Item -LiteralPath "$WslProject\metadata-image.tar", "$WslProject\metadata-project.tar.gz" -Destination $WindowsDownloads
Get-Item -LiteralPath "$WindowsDownloads\metadata-image.tar", "$WindowsDownloads\metadata-project.tar.gz" | Select-Object Name, Length, FullName
explorer.exe "$WindowsDownloads"
```

### Option C: copy using Windows Command Prompt

Use this instead of Options A/B. In **Command Prompt** (`cmd.exe`), run:

```bat
wsl --list --quiet
set "WSL_DISTRO=Ubuntu"
set "WSL_PROJECT=\\wsl.localhost\%WSL_DISTRO%\home\jessicalieu\classes\URBAN-SYN"
copy "%WSL_PROJECT%\metadata-image.tar" "%USERPROFILE%\Downloads\metadata-image.tar"
copy "%WSL_PROJECT%\metadata-project.tar.gz" "%USERPROFILE%\Downloads\metadata-project.tar.gz"
dir "%USERPROFILE%\Downloads\metadata-*"
explorer "%USERPROFILE%\Downloads"
```

Replace `Ubuntu` with the distribution name printed by the first command.
Options B/C read the archives through Windows' WSL file access, so keep WSL
running. The default destination in all three options is the same Downloads
folder; you only need to perform one copy option.
[Microsoft WSL file access documentation](https://learn.microsoft.com/en-us/windows/wsl/filesystems).

## 3. PuTTY: log into HPC and create the upload folder

1. On Windows, connect to SJSU VPN if off campus.
2. Open PuTTY. In **Session**, set **Host Name** to `coe-hpc1.sjsu.edu`,
   **Port** to `22`, and **Connection type** to **SSH**. Click **Open**.
3. Log in with your SJSU ID and HPC/SJSU credentials. A password prompt does
   not display characters while you type.
4. In that **PuTTY window**, run:

```bash
hostname
mkdir -p "$HOME/URBAN-SYN"
ls -ld "$HOME/URBAN-SYN"
```

Leave this PuTTY window open on HPC1 while you upload in step 4. In PuTTY's
default configuration, right-click pastes copied commands into the terminal.
If your account uses a different entry host, substitute that same host in
the PuTTY login and PSCP commands.

For first-time HPC3 setup, follow the COE-HPC3 section of the
[SJSU HPC guide](https://www.sjsu.edu/cmpe/current-students/hpc.php).

## 4. Windows terminal: upload using PuTTY's PSCP

### 4a. Install or locate `pscp.exe` on Windows

The full PuTTY Windows installer includes PSCP. Its usual path is:

```text
C:\Program Files\PuTTY\pscp.exe
```

If you have only `putty.exe`, get the installer or the standalone Windows
`pscp.exe` from the [official PuTTY downloads page](https://www.chiark.greenend.org.uk/~sgtatham/putty/latest.html).
If downloading standalone, save it to your Windows Downloads folder.
You do not need WinSCP for this workflow.

### 4b. PowerShell: upload both archives (recommended)

Open **Windows PowerShell** from the Start menu. Do not type these commands
inside PuTTY or WSL. Paste the following, replacing `YOUR_SJSU_ID`:

```powershell
$Pscp = 'C:\Program Files\PuTTY\pscp.exe'
$SjsuId = 'YOUR_SJSU_ID'
$HpcLogin = 'coe-hpc1.sjsu.edu'
$WindowsDownloads = Join-Path $env:USERPROFILE 'Downloads'
```

If you downloaded standalone `pscp.exe` into Downloads, replace `$Pscp`:

```powershell
$Pscp = Join-Path $WindowsDownloads 'pscp.exe'
```

In the **same PowerShell window**, check the executable and both archives:

```powershell
& $Pscp -V
Get-Item -LiteralPath "$WindowsDownloads\metadata-project.tar.gz", "$WindowsDownloads\metadata-image.tar" | Select-Object Name, Length, FullName
```

Both archives should be listed with nonzero lengths. If Downloads is at a
custom location, change `$WindowsDownloads` to that actual Windows path.
Now run this entire upload command on one line:

```powershell
& $Pscp -sftp -P 22 "$WindowsDownloads\metadata-project.tar.gz" "$WindowsDownloads\metadata-image.tar" "${SjsuId}@${HpcLogin}:URBAN-SYN/"
```

PSCP will prompt for authentication as needed, separately from your PuTTY
window. On a first connection, check the server fingerprint against the one
verified for your PuTTY connection before accepting it. Enter your HPC
password if requested; do not put the password in the command.

Wait for **both** files to finish transferring and the PowerShell prompt to
return. Immediately check:

```powershell
$LASTEXITCODE
```

`0` means success. If it is nonzero, resolve the displayed error and rerun the
upload before continuing. `URBAN-SYN/` is relative to your HPC home directory,
so this uploads into the folder created in step 3.
[Official PSCP command documentation](https://the.earth.li/~sgtatham/putty/latest/htmldoc/Chapter5.html).

### 4c. Command Prompt alternative

Use this **instead of step 4b** if you prefer `cmd.exe`. Open **Command Prompt**
on Windows and replace `YOUR_SJSU_ID`:

```bat
set "METADATA_PSCP=C:\Program Files\PuTTY\pscp.exe"
set "METADATA_SJSU_ID=YOUR_SJSU_ID"
set "METADATA_HPC_LOGIN=coe-hpc1.sjsu.edu"
"%METADATA_PSCP%" -V
dir "%USERPROFILE%\Downloads\metadata-project.tar.gz" "%USERPROFILE%\Downloads\metadata-image.tar"
"%METADATA_PSCP%" -sftp -P 22 "%USERPROFILE%\Downloads\metadata-project.tar.gz" "%USERPROFILE%\Downloads\metadata-image.tar" "%METADATA_SJSU_ID%@%METADATA_HPC_LOGIN%:URBAN-SYN/"
echo %ERRORLEVEL%
```

If using standalone PSCP, set
`METADATA_PSCP=%USERPROFILE%\Downloads\pscp.exe` before running the commands.
If Downloads is redirected, replace `%USERPROFILE%\Downloads` with its actual
path. Authenticate when prompted, wait for both uploads to complete, and
confirm the final exit code is `0`.

### 4d. PuTTY: verify the upload, then enter HPC3

Return to the **PuTTY window on HPC1** and run:

```bash
ls -lh "$HOME/URBAN-SYN/metadata-project.tar.gz" "$HOME/URBAN-SYN/metadata-image.tar"
ssh coe-hpc3
hostname
ls -lh "$HOME/URBAN-SYN/metadata-project.tar.gz" "$HOME/URBAN-SYN/metadata-image.tar"
```

If both files are visible on HPC3, continue to step 5. If the files were visible
on HPC1 but are missing on HPC3, the hosts do not share that folder for your
account. In PuTTY, use the following to return to HPC1 and copy them across
the internal SSH connection:

```bash
exit
ssh coe-hpc3 'mkdir -p "$HOME/URBAN-SYN"'
scp "$HOME/URBAN-SYN/metadata-project.tar.gz" "$HOME/URBAN-SYN/metadata-image.tar" coe-hpc3:URBAN-SYN/
ssh coe-hpc3
ls -lh "$HOME/URBAN-SYN/metadata-project.tar.gz" "$HOME/URBAN-SYN/metadata-image.tar"
```

This second `scp` runs on HPC1 and reads HPC1 files; the earlier `pscp.exe`
runs on Windows and reads Windows files. Do not extract the project archive
on Windows. Run the remaining build/submission commands in PuTTY on HPC3.

## 5. PuTTY/HPC: unpack and create the SIF image

```bash
cd ~/URBAN-SYN
tar -xzf metadata-project.tar.gz
mkdir -p logs
command -v apptainer || command -v singularity
```

If neither executable is available, run `module avail`, load the listed
Apptainer/Singularity module, and repeat the executable check. Then:

```bash
CONTAINER=$(command -v apptainer || command -v singularity)
"$CONTAINER" build hpc/metadata/metadata.sif docker-archive://metadata-image.tar
sinfo -o '%P %G %l'
```

This converts the uploaded image without downloading Python packages on HPC.
The job defaults to `gpuqm` and one H100, following the original baseline job.
If your cluster uses a different GPU partition/type, supply the available
`--partition`/`--gres` values shown by `sinfo` when submitting.

## 6. PuTTY/HPC: smoke test first

```bash
sbatch --time=00:20:00 hpc/metadata/train_nyc.sbatch --smoke
squeue -u "$USER"
```

Slurm prints a job number. Replace `12345` below with that number:

```bash
tail -f logs/diffrntraj_metadata-12345.out
```

Press Ctrl+C to stop following the log. It does not cancel the submitted job.
After completion, check:

```bash
cat outputs/metadata/job-12345/report.json
```

Proceed when the report has `"status": "passed"`. A smoke run trains only two
batches of a tiny model and generates four trajectories.

## 7. PuTTY/HPC: submit the actual run

```bash
sbatch hpc/metadata/train_nyc.sbatch --epochs 1000
```

This uses `data/split_by_user/` as the authoritative split, reruns the new
splitter/converter on the supplied raw FMM matches, pretrains road embeddings,
trains the encoder/denoiser together, and generates trajectories.

To also redo sampling and FMM matching from the split Parquets:

```bash
sbatch --export=ALL,FMM_MODE=sample-match \
  hpc/metadata/train_nyc.sbatch --epochs 1000
```

There is no need to keep PuTTY open after `sbatch` accepts the job. Use its new
job number to monitor logs and locate the output directory.

## 8. Windows terminal: download results using PSCP

If you used the separate-home fallback in step 4d, first run the following
in **PuTTY on HPC1**, replacing `12345` with the actual training job number:

```bash
mkdir -p "$HOME/URBAN-SYN/outputs/metadata"
scp -r coe-hpc3:URBAN-SYN/outputs/metadata/job-12345 "$HOME/URBAN-SYN/outputs/metadata/"
```

If your PuTTY window is still on HPC3, type `exit` once to return to HPC1
before that internal copy. Skip this internal copy when the home is shared.

After the training job finishes (and that copy, if needed), return to
**Windows PowerShell**. Set the actual training job number, not the earlier
smoke-test number:

```powershell
$Pscp = 'C:\Program Files\PuTTY\pscp.exe'
$SjsuId = 'YOUR_SJSU_ID'
$HpcLogin = 'coe-hpc1.sjsu.edu'
$MetadataJobId = '12345'
$WindowsResults = Join-Path $env:USERPROFILE 'Downloads\URBAN-SYN-results'
New-Item -ItemType Directory -Force -Path $WindowsResults | Out-Null
& $Pscp -sftp -P 22 -r "${SjsuId}@${HpcLogin}:URBAN-SYN/outputs/metadata/job-${MetadataJobId}" "$WindowsResults"
$LASTEXITCODE
explorer.exe "$WindowsResults"
```

Replace `$Pscp` if using standalone PSCP, authenticate when requested, and
confirm exit code `0`. The `-r` option copies the complete job folder.

Alternatively, in **Windows Command Prompt**:

```bat
set "METADATA_PSCP=C:\Program Files\PuTTY\pscp.exe"
set "METADATA_SJSU_ID=YOUR_SJSU_ID"
set "METADATA_HPC_LOGIN=coe-hpc1.sjsu.edu"
set "METADATA_JOB_ID=12345"
if not exist "%USERPROFILE%\Downloads\URBAN-SYN-results" mkdir "%USERPROFILE%\Downloads\URBAN-SYN-results"
"%METADATA_PSCP%" -sftp -P 22 -r "%METADATA_SJSU_ID%@%METADATA_HPC_LOGIN%:URBAN-SYN/outputs/metadata/job-%METADATA_JOB_ID%" "%USERPROFILE%\Downloads\URBAN-SYN-results"
echo %ERRORLEVEL%
explorer "%USERPROFILE%\Downloads\URBAN-SYN-results"
```

Replace the ID, job number, and executable path as appropriate.
For example, job `12345` will be saved locally at:

```text
C:\Users\YOUR_WINDOWS_USERNAME\Downloads\URBAN-SYN-results\job-12345\
```

The main files inside that folder are:

```text
report.json                       # pretraining/training/generation seconds
epochs.jsonl                      # per-epoch times and losses
best.pt                           # selected model + metadata encoder
generated/trajectories.parquet     # generated GPS/roads/rates/conditioning
generated/*.txt                   # original baseline per-length text format
```

See [README.md](README.md) for POI conditioning, fixed generation requests,
generation-only jobs, and the full output description.
