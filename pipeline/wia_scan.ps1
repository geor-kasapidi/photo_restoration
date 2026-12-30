param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("info", "scan")]
    [string]$Action,

    [string]$DeviceHint = "EPSON",
    [int]$Dpi = 150,
    [double]$LeftIn = 0.0,
    [double]$TopIn = 0.0,
    [double]$WidthIn = 0.0,
    [double]$HeightIn = 0.0,
    [int]$Brightness = 0,
    [int]$Contrast = 0,
    [string]$OutputBmp = ""
)

$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Runtime.WindowsRuntime

$asTaskGeneric1 = (
    [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object {
        $_.Name -eq 'AsTask' -and
        $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    }
)[0]

$asTaskGenericProg = (
    [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object {
        $_.Name -eq 'AsTask' -and
        $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2'
    }
)[0]

function Await-WinRtOp($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric1.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

function Await-WinRtProg($WinRtTask, $ResultType, $ProgressType) {
    $asTask = $asTaskGenericProg.MakeGenericMethod($ResultType, $ProgressType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

[Windows.Devices.Enumeration.DeviceInformation, Windows.Devices.Enumeration, ContentType=WindowsRuntime] | Out-Null
[Windows.Devices.Scanners.ImageScanner, Windows.Devices.Scanners, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.StorageFolder, Windows.Storage, ContentType=WindowsRuntime] | Out-Null

function Get-WiaFriendlyDetails([string]$hint) {
    try {
        $dm = New-Object -ComObject WIA.DeviceManager
        foreach ($d in $dm.DeviceInfos) {
            if ($d.Type -ne 1) { continue }
            $name = ""
            $mfr = ""
            $desc = ""
            foreach ($p in $d.Properties) {
                if ($p.Name -eq "Name") { $name = [string]$p.Value }
                elseif ($p.Name -eq "Manufacturer") { $mfr = [string]$p.Value }
                elseif ($p.Name -eq "Description") { $desc = [string]$p.Value }
            }
            if (-not $hint -or $name -like "*$hint*" -or $desc -like "*$hint*") {
                return @{ name = $name; manufacturer = $mfr; description = $desc }
            }
        }
    } catch { }
    return @{ name = ""; manufacturer = ""; description = "" }
}

$tempSubDir = $null
try {
    $selector = [Windows.Devices.Scanners.ImageScanner]::GetDeviceSelector()
    $devs = Await-WinRtOp ([Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync($selector)) ([Windows.Devices.Enumeration.DeviceInformationCollection])

    if ($devs.Count -eq 0) {
        throw "No WIA/WinRT scanner devices found. Check USB cable and scanner power."
    }

    $chosenDev = $null
    if ($DeviceHint) {
        foreach ($d in $devs) {
            if ($d.Name -like "*$DeviceHint*" -or $d.Id -like "*$DeviceHint*") {
                $chosenDev = $d
                break
            }
        }
    }
    if ($null -eq $chosenDev) {
        $chosenDev = $devs[0]
    }

    $scanner = Await-WinRtOp ([Windows.Devices.Scanners.ImageScanner]::FromIdAsync($chosenDev.Id)) ([Windows.Devices.Scanners.ImageScanner])
    if (-not $scanner.IsScanSourceSupported([Windows.Devices.Scanners.ImageScannerScanSource]::Flatbed)) {
        throw "Scanner '$($chosenDev.Name)' does not expose a flatbed scan source."
    }

    $fb = $scanner.FlatbedConfiguration
    $wiaDetails = Get-WiaFriendlyDetails -hint $DeviceHint
    $friendlyName = if ($wiaDetails.name) { $wiaDetails.name } else { [string]$chosenDev.Name }

    $bedWIn = [Math]::Round([double]$fb.MaxScanArea.Width, 4)
    $bedHIn = [Math]::Round([double]$fb.MaxScanArea.Height, 4)
    $minAreaW = [double]$fb.MinScanArea.Width
    $minAreaH = [double]$fb.MinScanArea.Height

    $scannerInfo = [ordered]@{
        name             = $friendlyName
        winrt_name       = [string]$chosenDev.Name
        manufacturer     = $wiaDetails.manufacturer
        description      = $wiaDetails.description
        device_id        = [string]$chosenDev.Id
        bed_width_in     = $bedWIn
        bed_height_in    = $bedHIn
        bed_width_mm     = [Math]::Round($bedWIn * 25.4, 2)
        bed_height_mm    = [Math]::Round($bedHIn * 25.4, 2)
        min_area_w_in    = [Math]::Round($minAreaW, 4)
        min_area_h_in    = [Math]::Round($minAreaH, 4)
        optical_h_dpi    = [int]$fb.OpticalResolution.DpiX
        optical_v_dpi    = [int]$fb.OpticalResolution.DpiY
        wia_min_dpi      = [int]$fb.MinResolution.DpiX
        wia_max_dpi      = [int]$fb.MaxResolution.DpiX
        backend          = "WinRT.Windows.Devices.Scanners.ImageScanner"
    }

    if ($Action -eq "info") {
        $result = [ordered]@{
            ok      = $true
            action  = "info"
            scanner = $scannerInfo
        }
        $result | ConvertTo-Json -Depth 6
        exit 0
    }

    if ([string]::IsNullOrWhiteSpace($OutputBmp)) {
        throw "OutputBmp path is required for Action=scan."
    }

    $minDpi = [int]$fb.MinResolution.DpiX
    $maxDpi = [int]$fb.MaxResolution.DpiX
    if ($Dpi -lt $minDpi -or $Dpi -gt $maxDpi) {
        throw "Requested DPI $Dpi is outside supported range [$minDpi..$maxDpi]."
    }

    # Configure lossless 24-bit Color RGB, neutral Brightness/Contrast
    $fb.ColorMode = [Windows.Devices.Scanners.ImageScannerColorMode]::Color
    $fb.Format = [Windows.Devices.Scanners.ImageScannerFormat]::DeviceIndependentBitmap

    $res = New-Object Windows.Devices.Scanners.ImageScannerResolution
    $res.DpiX = $Dpi
    $res.DpiY = $Dpi
    $fb.DesiredResolution = $res

    # Clamp Brightness and Contrast to hardware bounds
    $bClamped = [Math]::Max([int]$fb.MinBrightness, [Math]::Min([int]$fb.MaxBrightness, $Brightness))
    $cClamped = [Math]::Max([int]$fb.MinContrast, [Math]::Min([int]$fb.MaxContrast, $Contrast))
    $fb.Brightness = $bClamped
    $fb.Contrast = $cClamped

    # Compute and clamp scan region in inches
    $maxW = [double]$fb.MaxScanArea.Width
    $maxH = [double]$fb.MaxScanArea.Height

    $xIn = [Math]::Max(0.0, [Math]::Min($LeftIn, $maxW - $minAreaW))
    $yIn = [Math]::Max(0.0, [Math]::Min($TopIn, $maxH - $minAreaH))
    $wIn = if ($WidthIn -gt 0.0) { $WidthIn } else { $maxW - $xIn }
    $hIn = if ($HeightIn -gt 0.0) { $HeightIn } else { $maxH - $yIn }

    $wIn = [Math]::Max($minAreaW, [Math]::Min($wIn, $maxW - $xIn))
    $hIn = [Math]::Max($minAreaH, [Math]::Min($hIn, $maxH - $yIn))

    $rect = New-Object Windows.Foundation.Rect
    $rect.X = $xIn
    $rect.Y = $yIn
    $rect.Width = $wIn
    $rect.Height = $hIn
    $fb.SelectedScanRegion = $rect

    $outDir = Split-Path -Parent $OutputBmp
    if ($outDir -and -not (Test-Path $outDir)) {
        $null = New-Item -ItemType Directory -Path $outDir -Force
    }
    if (Test-Path $OutputBmp) {
        Remove-Item -Force $OutputBmp
    }

    # Scan into an isolated temp folder so WinRT's auto-generated filename never collides
    $tempSubDir = Join-Path $outDir ("_winrt_tmp_" + [Guid]::NewGuid().ToString("N"))
    $null = New-Item -ItemType Directory -Path $tempSubDir -Force
    $storageFolder = Await-WinRtOp ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync($tempSubDir)) ([Windows.Storage.StorageFolder])

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $scanOp = $scanner.ScanFilesToFolderAsync([Windows.Devices.Scanners.ImageScannerScanSource]::Flatbed, $storageFolder)
    $scanRes = Await-WinRtProg $scanOp ([Windows.Devices.Scanners.ImageScannerScanResult]) ([UInt32])
    $sw.Stop()

    if ($scanRes.ScannedFiles.Count -lt 1) {
        throw "Scanner completed without returning any image files."
    }

    $scannedPath = [string]$scanRes.ScannedFiles[0].Path
    Move-Item -Force -Path $scannedPath -Destination $OutputBmp

    $actualRes = $fb.ActualResolution
    $actualRect = $fb.SelectedScanRegion

    $result = [ordered]@{
        ok          = $true
        action      = "scan"
        scanner     = $scannerInfo
        output_bmp  = $OutputBmp
        elapsed_sec = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
        capture     = [ordered]@{
            dpi_h          = [int]$actualRes.DpiX
            dpi_v          = [int]$actualRes.DpiY
            bits_per_pixel = 24
            color_mode     = [string]$fb.ColorMode
            format         = [string]$fb.Format
            brightness     = [int]$fb.Brightness
            contrast       = [int]$fb.Contrast
            region_inches  = [ordered]@{
                left   = [Math]::Round([double]$actualRect.X, 4)
                top    = [Math]::Round([double]$actualRect.Y, 4)
                width  = [Math]::Round([double]$actualRect.Width, 4)
                height = [Math]::Round([double]$actualRect.Height, 4)
            }
        }
    }
    $result | ConvertTo-Json -Depth 6
    exit 0
}
catch {
    $msg = $_.Exception.Message
    if ($_.Exception.InnerException) {
        $msg = $msg + " | " + $_.Exception.InnerException.Message
    }
    $err = [ordered]@{
        ok    = $false
        error = $msg
        type  = $_.Exception.GetType().FullName
    }
    $err | ConvertTo-Json -Depth 4
    exit 1
}
finally {
    if ($tempSubDir -and (Test-Path $tempSubDir)) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tempSubDir
    }
}
