# mochax

Build me a skill called "mochax" for Windows: one command that stops the machine from sleeping, blanking the screen or auto-locking during long runs, and one that turns it off. Write it for the agent tool you are running in (a slash command or skill file with a short description saying to use it when a long run must not be interrupted). It has two parts: a PowerShell tray script and the instructions that start and stop it.

## Tray script

The script, mochax.ps1, runs on Windows PowerShell with no installs and no admin rights.

It loads System.Windows.Forms and System.Drawing, and takes a named mutex (Local\MochaxTray) first so a second copy exits at once. Every 50 seconds, and once at start, it calls kernel32 SetThreadExecutionState with ES_CONTINUOUS, ES_SYSTEM_REQUIRED and ES_DISPLAY_REQUIRED, then taps F15 down and up with user32 keybd_event. The execution state alone blocks sleep and display timeout but not the idle auto-lock; F15 is a key nothing uses, and it resets the idle timer. Pass the flags as uint32 (cast from a hex string), otherwise PowerShell reads 0x80000000 as a negative number.

It shows a tray icon (a coffee cup, drawn in code or loaded from .ico files beside the script) with the tooltip "Mochax: on for hh:mm" and a right-click menu item "Stop Mochax". The icon is black on a light taskbar and white on a dark one: read SystemUsesLightTheme under HKCU:\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize every 2 seconds, since the taskbar follows the system theme and not the app theme. On exit, in a finally block, stop the timers, dispose the icon and call SetThreadExecutionState with ES_CONTINUOUS alone so normal sleep and lock come back.

## Start and stop

The skill takes one optional argument.

With no argument, first check whether the script is already running:

```powershell
Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match '-File.*mochax\.ps1' }
```

If it returns a process, reply "Mochax is already on." Otherwise start it detached and hidden:

```powershell
Start-Process powershell.exe -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"<full path to mochax.ps1>"
```

Quote the path inside the argument if it contains spaces. Then reply "Mochax on. Run /mochax stop or right-click the tray icon to turn it off."

With "stop" or "off", run the same query, pipe it to ForEach-Object { Stop-Process -Id $_.ProcessId -Force }, and reply "Mochax off."

Keep the $PID exclusion and the -File match exactly. A looser filter such as CommandLine LIKE '%mochax.ps1%' matches the checking process itself, reports "already on" when nothing is running, and the screen turns off in the middle of the run.

## Install and auto-start

Install it so it also runs without the agent. Keep the script and its icons in one permanent per-user folder (for example a scripts folder under the agent's config directory in $env:USERPROFILE), not in a project or temp folder. Create two shortcuts named "Mochax.lnk" with the WScript.Shell COM object: one in [Environment]::GetFolderPath('Startup') so it starts at every sign-in, and one in [Environment]::GetFolderPath('Programs') so it can be started from the Start menu. Both target the full path of Windows PowerShell's powershell.exe with arguments -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "<full path to mochax.ps1>", WindowStyle 7 (minimized), and IconLocation set to the white .ico. If you draw the icons in code, save them as mochax-black.ico and mochax-white.ico during install so the shortcuts have a file to point at. Running the install twice must overwrite the same shortcuts, not add more.

Auto-start means the machine will not lock itself after sign-in until someone stops it, so tell me that before creating the Startup shortcut and skip that one shortcut if I say no. "stop" ends only the current session's run; it starts again at the next sign-in. Also support an "uninstall" argument that stops the process and removes both shortcuts. If the dotfiles or setup script on this machine installs other tools, add these steps to it so a new machine gets them too.

## Test

After installing, test: start, confirm exactly one process matches, start again and confirm it says already on, stop, and confirm no process is left. Launch each shortcut once and confirm it starts the same single process, then stop it. Read both shortcuts back and show their target and arguments. Say plainly that a real sign-in was not tested unless I signed out and in. Report what you actually ran. Tell me if a company policy forces a lock that this cannot override.
