# ESP32-S3-DevKitC-1 + ESP-IDF v5.x + `esp-csi` Windows Setup Guide

This guide gives step-by-step instructions to install **ESP-IDF v5.5.x** (verified latest v5.x stable branch: `v5.5.7` as of December 2026) on **Windows 11**, build and flash **Espressif `esp-csi`** onto two **ESP32-S3-DevKitC-1** boards (one dedicated transmitter `csi_send`, one receiver `csi_recv`), lock a fixed 2.4 GHz channel, and verify the serial CSI output.

> **Important:** Do not claim packet rate, subcarrier length, or phase stability until you have run these steps on your physical boards and verified them with `scripts/check_hardware.py`.

---

## 1. Prerequisites

1. Two **ESP32-S3-DevKitC-1** boards and two **USB data cables** (make sure they are data cables, not charge-only cables).
2. On the ESP32-S3-DevKitC-1, there are two USB-C ports:
   - **`UART` port** (via CP2102N/CH343 USB-to-UART bridge) — recommended first for flashing and reliable serial monitoring.
   - **`USB` port** (native ESP32-S3 USB-Serial/JTAG).
   Plug into the **`UART`** port for both boards unless you specifically configure USB-Serial/JTAG console.
3. Verify `git` is installed (confirmed present at `C:\Program Files\Git\cmd\git.exe`).
4. If Windows does not assign a COM port automatically when plugged in, install the Silicon Labs **CP210x Universal Windows Driver** from Silicon Labs and reboot if prompted.

---

## 2. Install ESP-IDF v5.5.x on Windows

1. Download the official **ESP-IDF Windows Installer** (or Espressif Installation Manager / EIM) from Espressif:
   - Installer page: `https://dl.espressif.com/dl/esp-idf/win_installer/esp-idf-tools-setup-online.html`
   - Docs: `https://docs.espressif.com/projects/esp-idf/en/stable/esp32/get-started/windows-setup.html`
2. Run the installer and select:
   - **ESP-IDF version:** Latest stable **v5.5.x** (e.g., `v5.5.7`).
   - **Install directory:** `C:\Espressif\` (default, avoid spaces or OneDrive paths).
   - **Tools / Components:** Keep defaults (Git, Python env for IDF, CMake, Ninja, Xtensa/ESP32-S3 toolchain, `esptool`).
3. When installation completes, open **"ESP-IDF 5.5 PowerShell"** (or **"ESP-IDF 5.5 CMD"**) from the Start Menu.
4. Verify `idf.py` works:
   ```powershell
   idf.py --version
   ```
   You should see `ESP-IDF v5.5.x`.

---

## 3. Clone `espressif/esp-csi`

In the **ESP-IDF 5.5 PowerShell** window, clone `esp-csi` to a short local path (not inside OneDrive):

```powershell
mkdir C:\esp_projects -ErrorAction SilentlyContinue
cd C:\esp_projects
git clone https://github.com/espressif/esp-csi.git
cd esp-csi\examples\get-started
```

Inside `examples/get-started/`, you will see:
- `csi_send/` — dedicated transmitter (`esp_now` or Wi-Fi frames)
- `csi_recv/` — dedicated receiver receiving from `csi_send`
- `csi_recv_router/` — fallback receiver capturing CSI from a 2.4 GHz router/hotspot

---

## 4. Identify Each Board's COM Port

1. Plug in **Board 1 (Transmitter)** via its **`UART`** port.
2. In PowerShell, list active COM ports:
   ```powershell
   [System.IO.Ports.SerialPort]::GetPortNames()
   ```
   Note its port (for example, `COM4` = Transmitter).
3. Plug in **Board 2 (Receiver)** via its **`UART`** port and run the command again.
   Note the new port (for example, `COM5` = Receiver).

---

## 5. Configure and Flash the Transmitter (`csi_send`)

> **Critical:** Both boards MUST use the **exact same fixed 2.4 GHz channel** (e.g., Channel `6`, or Channel `1`/`11` depending on least congestion in your room) and a high UART baud rate (`921600` or higher) on the receiver so 100 packets/s does not drop frames.

1. Go to `csi_send`:
   ```powershell
   cd C:\esp_projects\esp-csi\examples\get-started\csi_send
   idf.py set-target esp32s3
   ```
2. Open `main\app_main.c` and inspect the channel and packet interval settings:
   - Locate `CONFIG_LESS_INTERFERENCE_CHANNEL` (or `esp_wifi_set_channel(...)`) and set the fixed 2.4 GHz channel (e.g., `6`).
   - Check the transmit interval (e.g., `10 ms` / `usleep` / FreeRTOS delay `pdMS_TO_TICKS(10)` for ~100 packets/s). Leave at the example's tested default first, or note the exact interval you set so we can measure actual delivered Hz on the receiver.
3. Optional check in `idf.py menuconfig` (if exposed under *Example Configuration* / *Component config -> ESP System Settings -> Channel for console output*):
   ```powershell
   idf.py menuconfig
   ```
   Ensure UART console baud rate is `921600` (or `115200` on TX is fine, `921600` recommended for consistency).
4. Build and flash **Board 1 (Transmitter)** (replace `COM4` with your TX port):
   ```powershell
   idf.py -p COM4 build flash
   ```
   *(If flashing fails to connect, hold the **BOOT** button, tap **RST**, release **BOOT**, then re-run `idf.py -p COM4 flash`.)*

---

## 6. Configure and Flash the Receiver (`csi_recv`)

1. Go to `csi_recv`:
   ```powershell
   cd C:\esp_projects\esp-csi\examples\get-started\csi_recv
   idf.py set-target esp32s3
   ```
2. Open `main\app_main.c` and set the **exact same fixed 2.4 GHz channel** (`CONFIG_LESS_INTERFERENCE_CHANNEL` / `esp_wifi_set_channel(...)`) as `csi_send` (e.g., `6`).
3. Run `idf.py menuconfig` and configure high-speed serial output to avoid UART bottlenecks at ~100 Hz:
   - Go to `Component config` -> `ESP System Settings` -> `Channel for console output` -> ensure **UART0** (or your active USB-UART port).
   - Set **UART console baud rate** (`CONFIG_ESP_CONSOLE_UART_BAUDRATE`) to **`921600`** (or `1500000` if your CP210x cable is stable).
   - Save (`S`) and exit (`Q`).
4. Build and flash **Board 2 (Receiver)** (replace `COM5` with your RX port):
   ```powershell
   idf.py -p COM5 build flash
   ```

---

## 7. Verify Serial Output & Run Wi-FiSense Hardware Check

1. First, verify raw serial lines in ESP-IDF monitor (press `Ctrl+]` to exit monitor):
   ```powershell
   idf.py -p COM5 -b 921600 monitor
   ```
   You should see lines starting with `CSI_DATA,` containing 25 comma-separated fields ending with a `[...]` array of signed integers.
2. **Close `idf.py monitor`** (`Ctrl+]`) so the COM port is not locked.
3. Return to your Wi-FiSense workspace (`c:\Users\madhu\OneDrive\Desktop\Wifisense`) and run the capability check script:
   ```powershell
   .\.venv\Scripts\python.exe scripts\check_hardware.py --port COM5 --baud 921600 --duration 5
   ```
4. Share the exact JSON/text output from `check_hardware.py` (COM port, measured packets/s, `len`/subcarrier count, `first_word` status, and raw phase check).

---

## 8. Fallback Mode: Single Receiver + 2.4 GHz Router / Phone Hotspot (`csi_recv_router`)

If you need to test against a 2.4 GHz router or hotspot instead of the second ESP32-S3:
1. Lock your router/hotspot to a **fixed 2.4 GHz channel** (disable auto-channel / 5 GHz band steering for the test SSID).
2. Flash `C:\esp_projects\esp-csi\examples\get-started\csi_recv_router` onto the receiver ESP32-S3 with `idf.py set-target esp32s3`, setting Wi-Fi SSID/password and `921600` baud in `idf.py menuconfig`.
3. Generate steady packet traffic (e.g., continuous ping at fixed interval from the laptop on the same 2.4 GHz SSID) and run `scripts\check_hardware.py`.
