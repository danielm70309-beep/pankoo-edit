# Pankoo Edit (demo)

Turns your Minecraft Crystal PvP recordings and a song into an edited montage. It finds the kills and combos, cuts them to the drums of the song, adds effects and exports the video. Everything runs on your own PC, nothing is uploaded.

This is the demo: it may change often, and some things are still being tried out.

## Start it
You need Windows 10 or 11.
1. Press **Code > Download ZIP** on this page and unpack it.
2. Double-click **START.bat**. The first start downloads what it needs (Python if you agree, video libraries, FFmpeg) into this folder. That takes a few minutes.
3. Add clips, pick a song, press **Make my edit**.

No window appears? Install the "WebView2 Runtime" from Microsoft. Windows 11 already has it.

## What it can do
- Finds kills, combos, totem pops and your own deaths, with different texture packs and mods
- Puts cuts and kills on drums you can hear. Fights always run at real speed
- Many editing styles, or **Auto**, which picks one that fits the song
- Choose the effect for every kill yourself, or switch off effects you don't like
- **Like** and **Don't like** on clips teach it your taste
- Exports in the resolution and frame rate of your recording

## Good to know
- Kills are found by several signs together, such as the English chat line, dropped items and the opponent vanishing. With a hidden chat or another language you may be asked, or you mark the kill yourself.
- Only use songs you are allowed to use when you publish a video.

## For developers
Python 3.11 to 3.13, OpenCV, NumPy, SciPy, FFmpeg and one HTML page in a WebView2 window.
- `montage/crystal.py`, `fatal.py`, `deaths.py`, `hotbar.py`, `pops.py`: reading recordings
- `montage/music.py`, `song.py`: reading songs
- `montage/planner.py`, `director.py`, `approach.py`, `fx.py`, `review.py`: deciding what happens when
- `montage/render.py`, `effects.py`, `sound.py`: making the video
- `templates/`, `knowledge/effects.json`: styles and effects as JSON
- Tests: `runtime\Scripts\python tests\run_tests.py` (about 10 minutes)

## Credits
The styles were built by studying edits that people like. Thanks to the editors who share their work and tutorials, among them Zayy. No footage, music or plugins of others are included.

## Licence
MIT, see [LICENSE](LICENSE). You may use, change and share this as long as the name stays in it. Python, FFmpeg and the libraries are downloaded from their makers and have their own licences.

Not affiliated with Mojang or Microsoft. Minecraft is a trademark of Mojang Synergies AB.
