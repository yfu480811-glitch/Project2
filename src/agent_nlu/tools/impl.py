"""Offline tool implementations."""

from __future__ import annotations


def get_weather(city: str, date: str | None = None) -> dict[str, object]:
    when = date or "今天"
    return {
        "ok": True,
        "message": f"{city}{when}天气：晴，25°C",
        "data": {"city": city, "date": when, "weather": "晴", "temperature_c": 25},
    }


def set_alarm(
    time: str, date: str | None = None, label: str | None = None
) -> dict[str, object]:
    return {
        "ok": True,
        "message": f"闹钟已设置：{date or '今天'} {time}"
        + (f"（{label}）" if label else ""),
        "data": {"time": time, "date": date, "label": label},
    }


def play_music(song: str | None = None, artist: str | None = None) -> dict[str, object]:
    if song and artist:
        message = f"正在播放 {artist} - {song}"
    elif song:
        message = f"正在播放 {song}"
    elif artist:
        message = f"正在播放 {artist} 的歌曲"
    else:
        message = "正在随机播放音乐"
    return {
        "ok": True,
        "message": message,
        "data": {"song": song, "artist": artist},
    }


def control_device(
    device: str,
    action: str,
    room: str | None = None,
    value: str | None = None,
) -> dict[str, object]:
    location = f"{room}" if room else "默认房间"
    suffix = f"，目标值 {value}" if value else ""
    return {
        "ok": True,
        "message": f"已在{location}对{device}执行{action}{suffix}",
        "data": {"device": device, "action": action, "room": room, "value": value},
    }
