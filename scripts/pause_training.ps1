# Freezes the running training in place, or lets it go on. Nothing is lost while the laptop stays on or sleeps.
# After a shutdown, start scripts/train_queue.py instead: it continues from the last finished pass.
#   powershell -ExecutionPolicy Bypass -File scripts\pause_training.ps1            (pause)
#   powershell -ExecutionPolicy Bypass -File scripts\pause_training.ps1 -Resume
param([switch]$Resume)
Add-Type -Namespace Win -Name Nt -MemberDefinition @'
[DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
[DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h);
'@
$all = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
$ids = @($all | Where-Object { $_.CommandLine -match '-m boneage\.(train|perbone|sex) ' } | ForEach-Object { $_.ProcessId })
$ids += @($all | Where-Object { $ids -contains $_.ParentProcessId -and $ids -notcontains $_.ProcessId } | ForEach-Object { $_.ProcessId })
if (-not $ids) { 'No training is running.'; exit 1 }
foreach ($id in $ids) {
    $p = Get-Process -Id $id
    $frozen = -not ($p.Threads | Where-Object { $_.WaitReason -ne 'Suspended' })
    if ($Resume -eq $frozen) {  # never freeze twice: each freeze would need its own resume
        if ($Resume) { $r = [Win.Nt]::NtResumeProcess($p.Handle) } else { $r = [Win.Nt]::NtSuspendProcess($p.Handle) }
        "$id $(if ($Resume) {'resumed'} else {'paused'}) (code $r)"
    } else { "$id was already $(if ($Resume) {'running'} else {'paused'})" }
}
