' Project Ultron OMEGA-SPEC v5.0 - Silent Background Launcher (No Console Window)
Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "c:\Users\Ishant Dhiman\OneDrive\Desktop\myproject\ULTRON AI assistance"

' Ensure hardware-tuned Ollama daemon is active on-demand in background
WshShell.Run """C:\Users\Ishant Dhiman\AppData\Local\Programs\Ollama\ollama.exe"" serve", 0, False
WScript.Sleep 1000

' Launch Ultron Desktop Application (zero console window)
WshShell.Run """C:\Users\Ishant Dhiman\AppData\Local\Programs\Python\Python314\pythonw.exe"" desktop_app.py", 0, False
Set WshShell = Nothing
