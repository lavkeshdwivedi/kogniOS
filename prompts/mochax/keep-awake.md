---
name: keep-awake
description: Keep Windows from sleeping or locking (pass "stop" to turn off). Use when a long run on my own machine must not be interrupted by sleep or lock.
allowed-tools: PowerShell, Bash
---

Argument: `$ARGUMENTS`

The script is `$env:USERPROFILE\.claude\scripts\mochax.ps1`. If it is missing, copy it there from this repo's `prompts/mochax/mochax.ps1` first.

If the argument is `stop` or `off`, stop any running copy:

```powershell
Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match '-File.*mochax\.ps1' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```

Then reply "Keep awake off." and nothing else.

Otherwise run the same query without Stop-Process. It must exclude its own `$PID` and match only `-File ... mochax.ps1`, because a plain `CommandLine LIKE '%mochax.ps1%'` matches the checking process itself and falsely reports "already on". If a process is returned, reply "Keep awake is already on." Otherwise start it detached:

```powershell
Start-Process powershell.exe -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$env:USERPROFILE\.claude\scripts\mochax.ps1"
```

Then reply "Keep awake on. Run /keep-awake stop or right-click the tray icon to turn it off." and nothing else.
