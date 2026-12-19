import { Config } from "@remotion/cli/config";

Config.setVideoImageFormat("jpeg");
Config.setOverwriteOutput(true);
Config.setChromiumOpenGlRenderer("swiftshader");
Config.setBrowserExecutable(
  "/home/dylan/.cache/ms-playwright/chromium-1223/chrome-linux64/chrome"
);
