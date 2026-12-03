' Project Ultron OMEGA-SPEC v5.0 - Master One-Click Launcher
' Runs Ultron & Ai Desktop Cockpit with ZERO terminal or console window popups.
Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "c:\Users\Ishant Dhiman\OneDrive\Desktop\myproject\ULTRON AI assistance"

' Launch Ultron Desktop Application via pythonw.exe (0 = Hide window completely)
WshShell.Run """C:\Users\Ishant Dhiman\AppData\Local\Programs\Python\Python314\pythonw.exe"" desktop_app.py", 0, False
Set WshShell = Nothing
