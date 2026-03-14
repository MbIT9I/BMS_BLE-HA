"""Home Assistant coordinator for BLE Battery Management System integration."""

from collections import deque
import asyncio
from datetime import timedelta
from time import monotonic
from typing import Final

from aiobmsble import BMSInfo, BMSSample
from aiobmsble.basebms import BaseBMS
from bleak.backends.device import BLEDevice
from bleak.exc import BleakError

from homeassistant.components.bluetooth import (
    BluetoothServiceInfoBleak,
    async_last_service_info,
)
from homeassistant.components.bluetooth.const import DOMAIN as BLUETOOTH_DOMAIN
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import CONNECTION_BLUETOOTH, DeviceInfo
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed

from .const import DOMAIN, LOGGER, LOW_RSSI, UPDATE_INTERVAL


class BTBmsCoordinator(DataUpdateCoordinator[BMSSample]):
    """Update coordinator for a battery management system."""

    def __init__(
        self,
        hass: HomeAssistant,
        ble_device: BLEDevice,
        bms_device: BaseBMS,
        config_entry: ConfigEntry,
    ) -> None:
        """Initialize BMS data coordinator."""
        super().__init__(
            hass=hass,
            logger=LOGGER,
            name=config_entry.title,
            update_interval=timedelta(seconds=UPDATE_INTERVAL),
            always_update=False,  # only update when sensor value has changed
            config_entry=config_entry,
        )
        self._device: Final[BaseBMS] = bms_device
        self._io_lock: asyncio.Lock = asyncio.Lock()
        self._link_q: deque[bool] = deque(
            [False], maxlen=100
        )  # track BMS update issues
        self._mac: Final[str] = ble_device.address
        self._stale: bool = False  # indicates no BMS response for significant time

        LOGGER.debug(
            "Initializing coordinator for %s (%s) as %s",
            self.name,
            self._mac,
            bms_device.bms_id(),
        )

        if service_info := async_last_service_info(
            self.hass, address=self._mac, connectable=True
        ):
            LOGGER.debug("%s: advertisement: %s", self.name, service_info.as_dict())

        self.device_info = DeviceInfo(
            identifiers={(DOMAIN, self._mac), (BLUETOOTH_DOMAIN, self._mac)},
            connections={(CONNECTION_BLUETOOTH, self._mac)},
        )

    @property
    def rssi(self) -> int | None:
        """Return RSSI value for target BMS."""
        service_info: BluetoothServiceInfoBleak | None = async_last_service_info(
            self.hass, address=self._mac, connectable=True
        )
        return service_info.rssi if service_info else None

    @property
    def link_quality(self) -> int:
        """Gives the percentage of successful BMS reads out of the last 100 attempts."""
        return self._link_q.count(True) * 100 // len(self._link_q)

    async def async_shutdown(self) -> None:
        """Shutdown coordinator and any connection."""
        LOGGER.debug("Shutting down BMS (%s)", self.name)
        await super().async_shutdown()
        await self._device.disconnect(reset=True)

    def _device_stale(self) -> bool:
        """Check whether the device is stale and a reconnect is needed."""
        if self._link_q[-1]:
            self._stale = False
        elif (
            not self._stale
            and self.link_quality <= 10
            and list(self._link_q)[-10:] == [False] * 10
        ):
            rssi: Final[int | None] = self.rssi
            LOGGER.error(
                "%s: BMS is stale, triggering reconnect%s!",
                self.name,
                f", check signal strength ({rssi} dBm)"
                if rssi is not None and rssi < LOW_RSSI
                else "",
            )
            self._stale = True

        return self._stale

    async def _async_setup(self) -> None:
        """Fetch static device info.

        Some BMS BLE implementations can lock up on aggressive GATT service
        discovery. Treat device_info as best-effort during setup to avoid
        hard-failing the config entry and to reduce reconnect storms.
        """
        async with self._io_lock:
            bms_info: BMSInfo = {}
            try:
                bms_info = await asyncio.wait_for(
                    self._device.device_info(), timeout=30
                )
            except Exception as err:  # noqa: BLE001
                rssi: Final[int | None] = self.rssi
                LOGGER.warning(
                    "%s: device_info failed during setup; continuing with defaults%s: %s (%s)",
                    self.name,
                    f", check signal strength ({rssi} dBm)"
                    if rssi is not None and rssi < LOW_RSSI
                    else "",
                    err,
                    type(err).__name__,
                )
                try:
                    await self._device.disconnect(reset=True)
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.sleep(5)

            self.device_info.update(
                DeviceInfo(
                    name=bms_info.get("name") or self.name,
                    manufacturer=bms_info.get("manufacturer")
                    or self._device.INFO.get("default_manufacturer"),
                    model=bms_info.get("model") or self._device.INFO.get("default_model"),
                    sw_version=bms_info.get("sw_version") or bms_info.get("fw_version"),
                    hw_version=bms_info.get("hw_version"),
                    model_id=bms_info.get("model_id"),
                    serial_number=bms_info.get("serial_number"),
                )
            )

    async def _async_update_data(self) -> BMSSample:
        """Return the latest data from the device."""
        LOGGER.debug("%s: BMS data update", self.name)

        async with self._io_lock:
            if self._device_stale():
                await self._device.disconnect(reset=True)

            start: Final[float] = monotonic()
            try:
                bms_data = await asyncio.wait_for(
                    self._device.async_update(), timeout=25
                )
                if not bms_data:
                    raise UpdateFailed("no valid data received.")
            except TimeoutError as err:
                try:
                    await self._device.disconnect(reset=True)
                except Exception:  # noqa: BLE001
                    pass
                raise UpdateFailed(
                    translation_domain=DOMAIN,
                    translation_key="bms_timeout",
                ) from err
            except (BleakError, EOFError) as err:
                try:
                    await self._device.disconnect(reset=True)
                except Exception:  # noqa: BLE001
                    pass

                rssi: Final[int | None] = self.rssi
                raise UpdateFailed(
                    translation_domain=DOMAIN,
                    translation_key="bms_com_fail_rssi"
                    if rssi is not None and rssi < LOW_RSSI
                    else "bms_com_fail",
                    translation_placeholders={
                        "rssi": f"{rssi}" if rssi is not None else "--",
                        "err_msg": f"{err!s} ({type(err).__name__})",
                    },
                ) from err
            finally:
                self._link_q.extend(
                    [False] * (1 + int((monotonic() - start) / UPDATE_INTERVAL))
                )

            self._link_q[-1] = True
            LOGGER.debug("%s: BMS data sample %s", self.name, bms_data)
            return bms_data