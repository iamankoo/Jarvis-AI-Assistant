import os
import sys
import time
import shutil
import subprocess
import psutil
import pyautogui
import platform
from typing import List
from dataclasses import dataclass
import pyperclip

@dataclass
class FileResult:
    name: str
    path: str

class DesktopAgent:
    def __init__(self):
        self.app_mapping = {
            "chrome": ["google-chrome", "chrome.exe", "chrome"],
            "vscode": ["code"],
            "vs code": ["code"],
            "terminal": ["gnome-terminal", "konsole", "cmd", "wt"],
            "spotify": ["spotify", "spotify.exe"],
            "whatsapp": ["whatsapp", "whatsapp.exe"],
            "notepad": ["gedit", "kate", "notepad.exe", "notepad"],
            "file manager": ["nautilus", "dolphin", "explorer.exe", "explorer"],
            "calculator": ["calc", "gnome-calculator", "calculator"],
            "discord": ["discord", "discord.exe"],
            "slack": ["slack", "slack.exe"],
            "zoom": ["zoom", "zoom.exe"],
            "excel": ["excel", "excel.exe"],
            "word": ["winword", "winword.exe"],
            "powerpoint": ["powerpnt", "powerpnt.exe"],
            "vlc": ["vlc", "vlc.exe"],
            "edge": ["msedge", "msedge.exe"],
            "firefox": ["firefox", "firefox.exe"],
            "brave": ["brave", "brave.exe"],
            "steam": ["steam", "steam.exe"],
            "obs": ["obs", "obs64.exe"],
            "teams": ["teams", "msteams.exe"],
            "telegram": ["telegram", "telegram.exe"],
            "paint": ["mspaint", "mspaint.exe"],
            "task manager": ["taskmgr", "taskmgr.exe"],
            "settings": ["control", "ms-settings:"],
            "calendar": ["outlook", "calendar"],
            "mail": ["outlook", "mail"],
            "postman": ["postman", "postman.exe"],
            "figma": ["figma", "figma.exe"],
            "notion": ["notion", "notion.exe"],
            "docker": ["docker", "docker desktop.exe"]
        }

    def _resolve_executable(self, app_name: str) -> str | None:
        key = app_name.lower().strip()
        candidates = self.app_mapping.get(key, [key])
        for cand in candidates:
            if cand.endswith(".exe"):
                # On Windows, sometimes `shutil.which` fails if not in PATH, but shell=True might find it.
                # Let's still try which first
                path = shutil.which(cand)
                if path: return path
                # Fallback to just the string (Windows will search PATH during subprocess)
                return cand
            else:
                path = shutil.which(cand)
                if path: return path
        return candidates[0] if candidates else None

    async def open_app(self, app_name: str) -> str:
        exe = self._resolve_executable(app_name)
        if not exe:
            return f"Could not find executable for {app_name}."
        
        try:
            # We use shell=True on windows to handle shortcuts and ms-settings
            is_windows = platform.system() == "Windows"
            subprocess.Popen(exe, shell=is_windows)
            # Wait for window
            time.sleep(2) # Give it 2 seconds
            return f"Opened {app_name}."
        except Exception as e:
            return f"Failed to open {app_name}: {str(e)}"

    async def close_app(self, app_name: str) -> str:
        exe_names = self.app_mapping.get(app_name.lower().strip(), [app_name])
        closed = False
        for proc in psutil.process_iter(['name']):
            try:
                name = proc.info['name']
                if name and any(cand.lower() in name.lower() for cand in exe_names):
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except psutil.TimeoutExpired:
                        proc.kill()
                    closed = True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        if closed:
            return f"Closed {app_name}."
        return f"Could not find running instance of {app_name}."

    async def switch_to_app(self, app_name: str) -> str:
        # Cross platform switching is complex. Usually requires pygetwindow on Windows or xdotool on Linux.
        # Fallback to trying to re-open which sometimes brings to front
        await self.open_app(app_name)
        return f"Switched to {app_name}."

    async def volume_up(self, amount: int = 10) -> str:
        if platform.system() == "Windows":
            # Using pycaw
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            current = volume.GetMasterVolumeLevelScalar()
            new_vol = min(1.0, current + (amount / 100.0))
            volume.SetMasterVolumeLevelScalar(new_vol, None)
        else:
            for _ in range(amount // 2): pyautogui.press('volumeup')
        return f"Volume increased by {amount}%."

    async def volume_down(self, amount: int = 10) -> str:
        if platform.system() == "Windows":
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            current = volume.GetMasterVolumeLevelScalar()
            new_vol = max(0.0, current - (amount / 100.0))
            volume.SetMasterVolumeLevelScalar(new_vol, None)
        else:
            for _ in range(amount // 2): pyautogui.press('volumedown')
        return f"Volume decreased by {amount}%."

    async def mute(self) -> str:
        pyautogui.press('volumemute')
        return "Muted system volume."

    async def unmute(self) -> str:
        pyautogui.press('volumemute') # Toggle
        return "Unmuted system volume."

    async def set_volume(self, level: int) -> str:
        level = max(0, min(100, level))
        if platform.system() == "Windows":
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            volume.SetMasterVolumeLevelScalar(level / 100.0, None)
        return f"Volume set to {level}%."

    async def play_pause(self) -> str:
        pyautogui.press('playpause')
        return "Toggled media playback."

    async def next_track(self) -> str:
        pyautogui.press('nexttrack')
        return "Skipped to next track."

    async def prev_track(self) -> str:
        pyautogui.press('prevtrack')
        return "Returned to previous track."

    async def lock_screen(self) -> str:
        if platform.system() == "Windows":
            subprocess.run(["rundll32.exe", "user32.dll,LockWorkStation"])
        elif platform.system() == "Linux":
            subprocess.run(["xdg-screensaver", "lock"])
        elif platform.system() == "Darwin":
            subprocess.run(["pmset", "displaysleepnow"])
        return "Screen locked."

    async def take_screenshot(self, save_path: str = "screenshot.png") -> str:
        pyautogui.screenshot(save_path)
        return f"Screenshot saved to {save_path}."

    async def shutdown(self, delay: int = 30) -> str:
        if platform.system() == "Windows":
            subprocess.run(["shutdown", "/s", "/t", str(delay)])
        else:
            subprocess.run(["shutdown", f"+{delay//60}"])
        return f"System will shut down in {delay} seconds."

    async def restart(self, delay: int = 30) -> str:
        if platform.system() == "Windows":
            subprocess.run(["shutdown", "/r", "/t", str(delay)])
        else:
            subprocess.run(["shutdown", "-r", f"+{delay//60}"])
        return f"System will restart in {delay} seconds."

    async def open_file(self, path_or_name: str) -> str:
        if os.path.exists(path_or_name):
            if platform.system() == "Windows": os.startfile(path_or_name)
            elif platform.system() == "Darwin": subprocess.call(["open", path_or_name])
            else: subprocess.call(["xdg-open", path_or_name])
            return f"Opened {path_or_name}."
        
        # Search
        results = await self.search_files(path_or_name, os.path.expanduser("~\\Documents"))
        if results:
            best_match = results[0].path
            if platform.system() == "Windows": os.startfile(best_match)
            elif platform.system() == "Darwin": subprocess.call(["open", best_match])
            else: subprocess.call(["xdg-open", best_match])
            return f"Opened closest match: {best_match}."
            
        return f"Could not find file {path_or_name}."

    async def search_files(self, query: str, path: str = "~") -> List[FileResult]:
        search_path = os.path.expanduser(path)
        results = []
        try:
            for root, dirs, files in os.walk(search_path):
                for file in files:
                    if query.lower() in file.lower():
                        results.append(FileResult(file, os.path.join(root, file)))
                        if len(results) >= 10: # Limit
                            return results
        except Exception:
            pass
        return results

    async def open_folder(self, path: str) -> str:
        exp_path = os.path.expanduser(path)
        if platform.system() == "Windows": os.startfile(exp_path)
        elif platform.system() == "Darwin": subprocess.call(["open", exp_path])
        else: subprocess.call(["xdg-open", exp_path])
        return f"Opened folder {exp_path}."

    async def get_clipboard(self) -> str:
        return pyperclip.paste()

    async def set_clipboard(self, text: str) -> str:
        pyperclip.copy(text)
        return "Copied to clipboard."
