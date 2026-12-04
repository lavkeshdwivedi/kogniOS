# Keeps Windows awake and unlocked while running. Lives in the system tray.
# Right-click the tray icon and pick "Stop Mochax" to restore normal sleep/lock behavior.

Add-Type -AssemblyName System.Windows.Forms, System.Drawing

# One tray icon only, since both startup and the Start menu can launch this
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, 'Local\MochaxTray', [ref]$createdNew)
if (-not $createdNew) { exit 0 }

Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class KeepAwake {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
    [DllImport("user32.dll")]
    public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);
}
"@

$ES_CONTINUOUS       = [uint32]'0x80000000'
$ES_SYSTEM_REQUIRED  = [uint32]'0x00000001'
$ES_DISPLAY_REQUIRED = [uint32]'0x00000002'
$VK_F15 = 0x7E
$KEYUP  = 0x0002

$started = Get-Date

$tray = New-Object System.Windows.Forms.NotifyIcon
function New-CupIcon($color) {
    # Coffee cup drawn in code, so the script needs no .ico files
    $bmp = New-Object System.Drawing.Bitmap 32, 32
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'
    $brush = New-Object System.Drawing.SolidBrush $color
    $pen = New-Object System.Drawing.Pen $color, 3
    $g.FillRectangle($brush, 5, 14, 17, 12)
    $g.DrawEllipse($pen, 19, 15, 8, 7)
    $g.DrawLine($pen, 9, 4, 9, 10)
    $g.DrawLine($pen, 15, 4, 15, 10)
    $g.Dispose()
    $icon = [System.Drawing.Icon]::FromHandle($bmp.GetHicon())
    $bmp.Dispose()
    $icon
}
$icons = @{
    Light = New-CupIcon ([System.Drawing.Color]::Black)
    Dark  = New-CupIcon ([System.Drawing.Color]::White)
}
$themeKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize'
$syncIcon = {
    # Taskbar follows the system (not app) theme
    $light = (Get-ItemProperty $themeKey -Name SystemUsesLightTheme -ErrorAction SilentlyContinue).SystemUsesLightTheme -eq 1
    $want = if ($light) { $icons.Light } else { $icons.Dark }
    if ($tray.Icon -ne $want) { $tray.Icon = $want }
}
& $syncIcon
$tray.Text = 'Mochax: on'
$tray.Visible = $true

$menu = New-Object System.Windows.Forms.ContextMenuStrip
$stopItem = $menu.Items.Add('Stop Mochax')
$stopItem.add_Click({ [System.Windows.Forms.Application]::Exit() })
$tray.ContextMenuStrip = $menu

$tick = {
    # Block system sleep and display timeout
    [KeepAwake]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_DISPLAY_REQUIRED) | Out-Null
    # Tap F15 (no-op key) to reset the idle timer so the session doesn't auto-lock
    [KeepAwake]::keybd_event($VK_F15, 0, 0, [UIntPtr]::Zero)
    [KeepAwake]::keybd_event($VK_F15, 0, $KEYUP, [UIntPtr]::Zero)
    $tray.Text = 'Mochax: on for {0:hh\:mm}' -f ((Get-Date) - $started)
}

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 50000
$timer.add_Tick($tick)
$timer.Start()
& $tick

$themeTimer = New-Object System.Windows.Forms.Timer
$themeTimer.Interval = 2000
$themeTimer.add_Tick($syncIcon)
$themeTimer.Start()

try {
    [System.Windows.Forms.Application]::Run()
}
finally {
    $timer.Stop()
    $themeTimer.Stop()
    $tray.Visible = $false
    $tray.Dispose()
    [KeepAwake]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}
