#!/usr/bin/env python3
"""Record a short screen capture of the demo actually being used.

Needs playwright (`pip install playwright`) and a local Chrome. Output:
demo/video/*.webm, converted to demo/demo.mp4 with ffmpeg if it is installed.
"""
import os, time
from playwright.sync_api import sync_playwright

URL = "file://" + os.path.abspath("demo/index.html")
OUT = os.path.abspath("demo/video")


def main():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
        ctx = b.new_context(viewport={"width": 1280, "height": 880},
                            record_video_dir=OUT,
                            record_video_size={"width": 1280, "height": 880})
        pg = ctx.new_page()
        pg.goto(URL)
        pg.wait_for_timeout(1200)

        # 1) pick the fever preset
        pg.get_by_role("button", name="حرارة + كحة + نهجان").click()
        pg.wait_for_timeout(2600)

        # 2) add one finding the preset does not include, typed through search
        pg.fill("#search", "فقدان وزن")
        pg.wait_for_timeout(900)
        pg.locator(".item").first.click()
        pg.wait_for_timeout(2200)
        pg.fill("#search", "")
        pg.wait_for_timeout(700)

        # 3) switch to English
        pg.click("#lang")
        pg.wait_for_timeout(2400)

        # 4) back to Arabic, change age
        pg.click("#lang")
        pg.wait_for_timeout(800)
        pg.fill("#age", "72")
        pg.dispatch_event("#age", "input")
        pg.wait_for_timeout(2600)

        ctx.close()   # writes the video
        b.close()
    print("videos:", os.listdir(OUT))


if __name__ == "__main__":
    main()
