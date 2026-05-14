from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Any

import httpx
import matplotlib.pyplot as plt
import pandas as pd
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ChatAction
from telegram.error import BadRequest
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

from app.config import get_settings
from app.ml.profiles import available_model_profiles, get_model_profile


settings = get_settings()
logger = logging.getLogger(__name__)

MARKET_TZ = "Europe/Moscow"

STRATEGY_THRESHOLDS = {
    "conservative": (0.60, 0.40),
    "balanced": (0.55, 0.45),
    "aggressive": (0.52, 0.48),
}

MODE_LABELS = {
    "conservative": "осторожный",
    "balanced": "сбалансированный",
    "aggressive": "агрессивный",
}
PROFILE_LABELS = {
    "balanced": "Balanced",
    "roc": "ROC / апсайд",
}
def _default_backtest_window() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    end_date = now.date().isoformat()
    start_date = (now - timedelta(days=settings.bot_backtest_lookback_days)).date().isoformat()
    return start_date, end_date


DEFAULT_BACKTEST_START, DEFAULT_BACKTEST_END = _default_backtest_window()


def _forecast_horizon_text(profile_name: str) -> str:
    profile = get_model_profile(profile_name)
    hours = profile.target_horizon * settings.default_interval // 60
    if not hours:
        return f"{profile.target_horizon} свечей"
    if hours % 10 == 1 and hours % 100 != 11:
        suffix = "час"
    elif hours % 10 in (2, 3, 4) and hours % 100 not in (12, 13, 14):
        suffix = "часа"
    else:
        suffix = "часов"
    return f"{hours} торговых {suffix}"


def _forecast_target_text(profile_name: str) -> str:
    profile = get_model_profile(profile_name)
    if profile.target_mode == "fixed":
        return f"рост более {profile.target_threshold:.2%} на горизонте прогноза"
    if profile.target_mode == "triple_barrier":
        return "выраженное движение цены вне нейтральной зоны"
    if profile.target_mode == "volatility_adjusted":
        return "рост выше динамического порога по волатильности"
    return "рост цены на горизонте прогноза"


def _main_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Выбрать акцию", callback_data="menu:ticker"),
                InlineKeyboardButton("ML-профиль", callback_data="menu:profile"),
            ],
            [
                InlineKeyboardButton("Режим риска", callback_data="menu:mode"),
            ],
            [
                InlineKeyboardButton("Прогноз", callback_data="action:predict"),
                InlineKeyboardButton("Цена", callback_data="action:price"),
            ],
            [
                InlineKeyboardButton("График", callback_data="action:chart"),
                InlineKeyboardButton("Бэктест", callback_data="action:backtest"),
            ],
            [InlineKeyboardButton("Статус моделей", callback_data="action:status")],
            [InlineKeyboardButton("Очистить чат", callback_data="action:clear")],
        ]
    )


def _ticker_keyboard() -> InlineKeyboardMarkup:
    rows = []
    tickers = settings.tracked_tickers
    for index in range(0, len(tickers), 2):
        rows.append([InlineKeyboardButton(ticker, callback_data=f"ticker:{ticker}") for ticker in tickers[index : index + 2]])
    rows.append([InlineKeyboardButton("Назад", callback_data="menu:main")])
    return InlineKeyboardMarkup(rows)


def _mode_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton("Осторожный", callback_data="mode:conservative")],
            [InlineKeyboardButton("Сбалансированный", callback_data="mode:balanced")],
            [InlineKeyboardButton("Агрессивный", callback_data="mode:aggressive")],
            [InlineKeyboardButton("Назад", callback_data="menu:main")],
        ]
    )


def _profile_keyboard() -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(PROFILE_LABELS.get(profile.name, profile.name), callback_data=f"profile:{profile.name}")]
        for profile in available_model_profiles()
    ]
    rows.append([InlineKeyboardButton("Назад", callback_data="menu:main")])
    return InlineKeyboardMarkup(rows)


def _selected_ticker(context: ContextTypes.DEFAULT_TYPE) -> str:
    return str(context.user_data.get("ticker") or settings.tracked_tickers[0]).upper()


def _selected_mode(context: ContextTypes.DEFAULT_TYPE) -> str:
    return str(context.user_data.get("mode") or "balanced")


def _selected_profile(context: ContextTypes.DEFAULT_TYPE) -> str:
    return str(context.user_data.get("profile") or "balanced")


def _selection_summary(context: ContextTypes.DEFAULT_TYPE) -> str:
    ticker = _selected_ticker(context)
    profile_name = _selected_profile(context)
    mode = _selected_mode(context)
    return (
        "Текущие настройки:\n"
        f"Акция: {ticker}\n"
        f"ML-профиль: {PROFILE_LABELS.get(profile_name, profile_name)}\n"
        f"Режим риска: {MODE_LABELS.get(mode, mode)}"
    )


def _remember_message(context: ContextTypes.DEFAULT_TYPE, message: Message | None) -> None:
    if message is None:
        return
    ids = context.user_data.setdefault("bot_message_ids", [])
    if message.message_id not in ids:
        ids.append(message.message_id)
    context.user_data["bot_message_ids"] = ids[-30:]


def _signal_by_mode(probability: float, mode: str, fallback_signal: str) -> str:
    buy_threshold, sell_threshold = STRATEGY_THRESHOLDS.get(mode, STRATEGY_THRESHOLDS["balanced"])
    if probability >= buy_threshold:
        return "BUY"
    if probability <= sell_threshold:
        return "SELL"
    return "HOLD"


def _api_detail(exc: httpx.HTTPStatusError) -> str:
    try:
        payload = exc.response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict) and payload.get("detail"):
        return str(payload["detail"])
    body = exc.response.text.strip()
    return body or f"HTTP {exc.response.status_code}"


def _api_transport_reason(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.ReadTimeout):
        return "API отвечает слишком долго. Это часто бывает во время тяжелого бэктеста или перезапуска сервиса."
    if isinstance(exc, httpx.ConnectTimeout):
        return "Не удалось дождаться соединения с API."
    if isinstance(exc, httpx.ConnectError):
        return "Не удалось подключиться к API. Проверьте, что контейнер api запущен и healthy."
    if isinstance(exc, httpx.ProxyError):
        return "Прокси не дал подключиться к API."
    message = str(exc).strip()
    return message or "Произошла неизвестная ошибка связи с API."


def _api_unavailable_message(exc: httpx.HTTPError) -> str:
    return f"API недоступен. {_api_transport_reason(exc)}"


def _api_failed_message(prefix: str, exc: httpx.HTTPStatusError) -> str:
    return f"{prefix}: {_api_detail(exc)}"


async def _api_get(path: str, params: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    last_error: httpx.RequestError | None = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(f"{settings.api_base_url}{path}", params=params)
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError as exc:
                raise httpx.HTTPError("API returned a non-JSON payload") from exc
            if not isinstance(payload, dict):
                raise httpx.HTTPError("API returned an unsupported JSON payload")
            return payload
        except httpx.HTTPStatusError:
            raise
        except httpx.RequestError as exc:
            last_error = exc
            if attempt == 0:
                await asyncio.sleep(1)
                continue
            raise
    if last_error is not None:
        raise last_error
    raise httpx.HTTPError("API request failed without explicit error")


async def _reply_or_edit(
    update: Update,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
    context: ContextTypes.DEFAULT_TYPE | None = None,
) -> None:
    if update.callback_query:
        message = update.callback_query.message
        if message and message.photo:
            sent = await message.reply_text(text, reply_markup=reply_markup)
            if context is not None:
                _remember_message(context, sent)
            return
        try:
            await update.callback_query.edit_message_text(text, reply_markup=reply_markup)
            if context is not None:
                _remember_message(context, message)
        except BadRequest:
            if message:
                sent = await message.reply_text(text, reply_markup=reply_markup)
                if context is not None:
                    _remember_message(context, sent)
    elif update.message:
        sent = await update.message.reply_text(text, reply_markup=reply_markup)
        if context is not None:
            _remember_message(context, sent)


async def _show_progress(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text: str,
    action: str = ChatAction.TYPING,
) -> Message | None:
    if update.effective_chat:
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=action)

    if update.callback_query:
        message = update.callback_query.message
        if message and not message.photo:
            try:
                await update.callback_query.edit_message_text(text)
                _remember_message(context, message)
                return message
            except BadRequest:
                pass
        if message:
            progress = await message.reply_text(text)
            _remember_message(context, progress)
            return progress
    if update.message:
        progress = await update.message.reply_text(text)
        _remember_message(context, progress)
        return progress
    return None


async def _finish_progress(
    progress_message: Message | None,
    update: Update,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    if progress_message:
        try:
            await progress_message.edit_text(text, reply_markup=reply_markup)
            return
        except BadRequest:
            await progress_message.reply_text(text, reply_markup=reply_markup)
            return
    await _reply_or_edit(update, text, reply_markup)


async def _handle_bot_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    error = context.error
    if error is not None:
        logger.error("Unhandled bot error", exc_info=(type(error), error, error.__traceback__))
    else:
        logger.error("Unhandled bot error without exception object")

    if isinstance(update, Update) and update.effective_chat:
        try:
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text=(
                    "Произошла непредвиденная ошибка в Telegram-боте.\n"
                    "Попробуйте повторить действие через несколько секунд."
                ),
                reply_markup=_main_keyboard(),
            )
        except Exception as notify_exc:  # pragma: no cover - defensive fallback
            logger.error(
                "Failed to notify user about bot error",
                exc_info=(type(notify_exc), notify_exc, notify_exc.__traceback__),
            )


async def _show_home(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ticker = _selected_ticker(context)
    mode = _selected_mode(context)
    profile_name = _selected_profile(context)
    profile = get_model_profile(profile_name)
    text = (
        "MOEX IIS — интеллектуальный помощник по акциям Московской биржи.\n"
        "Для начала работы выберите действие кнопками ниже.\n\n"
        "Бот берёт рыночные свечи MOEX, использует обученный ансамбль "
        "CatBoost + LightGBM + MLP через StackingClassifier и показывает:\n"
        "- прогноз BUY / SELL / HOLD;\n"
        "- текущую цену, high/low и объём;\n"
        "- график цены и объёма;\n"
        "- метрики исторического бэктеста стратегии;\n"
        "- статус активных моделей.\n\n"
        f"{_selection_summary(context)}\n"
        f"Горизонт прогноза: ближайшие {_forecast_horizon_text(profile_name)}.\n"
        f"ML-цель модели: {_forecast_target_text(profile_name)}.\n"
        f"Пояснение профиля: {profile.description}\n\n"
        "Выберите действие кнопками ниже."
    )
    await _reply_or_edit(update, text, reply_markup=_main_keyboard(), context=context)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _show_home(update, context)


async def clear_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat = update.effective_chat
    if chat is None:
        return

    message_ids = list(context.user_data.get("bot_message_ids", []))
    anchor_message_id = None
    if update.callback_query and update.callback_query.message:
        anchor_message_id = update.callback_query.message.message_id
    elif update.message:
        anchor_message_id = update.message.message_id
    if anchor_message_id is not None:
        message_ids.extend(range(max(1, anchor_message_id - 60), anchor_message_id + 1))

    for message_id in sorted(set(message_ids), reverse=True):
        try:
            await context.bot.delete_message(chat_id=chat.id, message_id=message_id)
        except BadRequest:
            continue

    context.user_data["bot_message_ids"] = []
    text = (
        "Чат очищен.\n\n"
        f"{_selection_summary(context)}\n\n"
        "Для начала работы выберите действие кнопками ниже."
    )
    sent = await context.bot.send_message(chat_id=chat.id, text=text, reply_markup=_main_keyboard())
    _remember_message(context, sent)


async def fallback_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _show_home(update, context)


async def predict(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ticker = context.args[0].upper() if context.args else _selected_ticker(context)
    await _send_prediction(update, context, ticker)


async def _send_prediction(update: Update, context: ContextTypes.DEFAULT_TYPE, ticker: str) -> None:
    mode = _selected_mode(context)
    profile_name = _selected_profile(context)
    profile = get_model_profile(profile_name)
    progress = await _show_progress(
        update,
        context,
        (
            f"Считаю прогноз по {ticker}...\n"
            f"Загружаю профиль {PROFILE_LABELS.get(profile_name, profile_name)} и последние свечи MOEX."
        ),
    )
    try:
        data = await _api_get(f"/predict/{ticker}", params={"profile": profile_name})
    except httpx.HTTPStatusError as exc:
        await _finish_progress(
            progress,
            update,
            _api_failed_message(f"Не удалось получить прогноз для {ticker}", exc),
            _main_keyboard(),
        )
        return
    except httpx.HTTPError as exc:
        logger.exception("API request failed")
        await _finish_progress(progress, update, _api_unavailable_message(exc), _main_keyboard())
        return

    probability = float(data["probability"])
    signal = _signal_by_mode(probability, mode, data["signal"])
    metrics = data["model_info"].get("metrics", {})
    threshold_value = metrics.get("decision_threshold")
    threshold_text = "н/д"
    if isinstance(threshold_value, (int, float)):
        threshold_text = f"{float(threshold_value):.2%}"
    text = (
        f"Прогноз по {data['ticker']}\n\n"
        f"ML-профиль: {PROFILE_LABELS.get(profile_name, profile_name)}\n"
        f"Последняя цена в базе: {data['price']:.2f} RUB\n"
        f"Горизонт прогноза: ближайшие {_forecast_horizon_text(profile_name)}\n"
        f"Что именно предсказывается: {data['model_info'].get('target_summary', _forecast_target_text(profile_name))}\n"
        f"Вероятность целевого события: {probability:.2%}\n"
        f"Режим риска: {MODE_LABELS.get(mode, mode)}\n"
        f"Рабочий порог модели: {threshold_text}\n"
        f"Сигнал: {signal}\n\n"
        "Как читать сигнал:\n"
        "- BUY: модель ожидает целевое движение вверх;\n"
        "- SELL: вероятность целевого движения вверх низкая;\n"
        "- HOLD: нет уверенного преимущества.\n\n"
        "Возвращайтесь к боту после обновления новых свечей или на следующий торговый день.\n\n"
        "Главные факторы прогноза:\n- "
        + "\n- ".join(data["explanation"])
    )
    await _finish_progress(progress, update, text, _main_keyboard())


async def price(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ticker = context.args[0].upper() if context.args else _selected_ticker(context)
    await _send_price(update, context, ticker)


async def _send_price(update: Update, context: ContextTypes.DEFAULT_TYPE, ticker: str) -> None:
    try:
        data = await _api_get(f"/market/{ticker}")
    except httpx.HTTPStatusError as exc:
        await _reply_or_edit(update, _api_failed_message(f"Не удалось получить цену для {ticker}", exc), _main_keyboard())
        return
    except httpx.HTTPError as exc:
        logger.exception("Market request failed")
        await _reply_or_edit(update, _api_unavailable_message(exc), _main_keyboard())
        return

    latest_time = pd.Timestamp(data["latest_time"]).tz_convert(MARKET_TZ)
    text = (
        f"Текущие рыночные данные: {data['ticker']}\n\n"
        f"Последняя доступная свеча: {latest_time:%d.%m.%Y %H:%M} МСК\n"
        f"Интервал свечи: {data['interval']} минут\n"
        f"Цена закрытия: {data['price']:.2f} RUB\n"
        f"High свечи: {data['high']:.2f}\n"
        f"Low свечи: {data['low']:.2f}\n"
        f"Объём свечи: {data['volume']:,.0f}\n\n"
        "Это не цена за день целиком, а последняя часовая свеча, доступная в MOEX и в базе данных."
    )
    await _reply_or_edit(update, text, _main_keyboard(), context=context)


async def chart(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ticker = context.args[0].upper() if context.args else _selected_ticker(context)
    await _send_chart(update, context, ticker)


async def _send_chart(update: Update, context: ContextTypes.DEFAULT_TYPE, ticker: str) -> None:
    progress = await _show_progress(
        update,
        context,
        f"Строю график по {ticker}...\nБеру последние часовые свечи, цену закрытия и объём.",
        ChatAction.UPLOAD_PHOTO,
    )
    try:
        data = await _api_get(f"/market/{ticker}", params={"days": 120})
    except httpx.HTTPStatusError as exc:
        await _finish_progress(
            progress,
            update,
            _api_failed_message(f"Не удалось построить график для {ticker}", exc),
            _main_keyboard(),
        )
        return
    except httpx.HTTPError as exc:
        logger.exception("Chart market request failed")
        await _finish_progress(progress, update, _api_unavailable_message(exc), _main_keyboard())
        return

    frame = pd.DataFrame(data["candles"]).tail(90).reset_index(drop=True)
    frame["time"] = pd.to_datetime(frame["time"], utc=True).dt.tz_convert(MARKET_TZ)
    frame["date_label"] = frame["time"].dt.date
    frame["volume_m"] = frame["volume"] / 1_000_000
    frame["x"] = range(len(frame))
    period_start = frame.iloc[0]["time"]
    period_end = frame.iloc[-1]["time"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
    fig.patch.set_facecolor("#f7f7f4")
    for axis in axes:
        axis.set_facecolor("#fbfbf8")
        axis.grid(True, axis="y", color="#d8d8d0", linewidth=0.7, alpha=0.8)

    day_groups = list(frame.groupby("date_label", sort=False))
    band_colors = ("#fbfbf8", "#eef4f2")
    for index, (_, day_frame) in enumerate(day_groups):
        start_x = int(day_frame["x"].iloc[0]) - 0.5
        end_x = int(day_frame["x"].iloc[-1]) + 0.5
        for axis in axes:
            axis.axvspan(start_x, end_x, color=band_colors[index % 2], alpha=0.7, zorder=0)
            axis.axvline(start_x, color="#c5cecc", linewidth=0.8, alpha=0.9, zorder=1)
    if day_groups:
        last_day = day_groups[-1][1]
        for axis in axes:
            axis.axvline(int(last_day["x"].iloc[-1]) + 0.5, color="#c5cecc", linewidth=0.8, alpha=0.9, zorder=1)

    for index, (_, day_frame) in enumerate(day_groups):
        axes[0].plot(
            day_frame["x"],
            day_frame["close"],
            color="#1f4e79",
            linewidth=2.2,
            label="Цена закрытия" if index == 0 else None,
            zorder=3,
        )
        axes[0].fill_between(day_frame["x"], day_frame["close"], frame["close"].min(), color="#1f4e79", alpha=0.08, zorder=2)
    last_row = frame.iloc[-1]
    axes[0].scatter([last_row["x"]], [last_row["close"]], color="#b23b3b", s=36, zorder=4)
    axes[0].annotate(
        f"{last_row['close']:.2f} RUB",
        xy=(last_row["x"], last_row["close"]),
        xytext=(-70, 14),
        textcoords="offset points",
        color="#333333",
        fontsize=10,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fbfbf8", "ec": "#c5cecc", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.8},
    )
    axes[0].set_title(
        f"{ticker}: цена закрытия и объём за {period_start:%d.%m.%Y} - {period_end:%d.%m.%Y}",
        fontsize=15,
        pad=12,
        weight="bold",
    )
    axes[0].set_ylabel("Цена, RUB")
    axes[0].legend(loc="upper left")

    axes[1].bar(frame["x"], frame["volume_m"], width=0.8, color="#6b8fb3", alpha=0.85, zorder=3)
    axes[1].set_ylabel("Объём, млн")
    axes[1].set_xlabel("Дата торгового дня, МСК. Разрыв линии означает отсутствие свечей между днями")
    tick_positions = [
        int(round((int(day_frame["x"].iloc[0]) + int(day_frame["x"].iloc[-1])) / 2))
        for _, day_frame in day_groups
    ]
    tick_labels = [day_frame["time"].iloc[0].strftime("%d.%m") for _, day_frame in day_groups]
    axes[1].set_xticks(tick_positions)
    axes[1].set_xticklabels(tick_labels)
    axes[1].set_xlim(-0.5, len(frame) - 0.5)
    fig.tight_layout()

    image = BytesIO()
    fig.savefig(image, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    image.seek(0)
    image.name = f"{ticker}_chart.png"

    caption = (
        f"{ticker}: последние {len(frame)} часовых свечей. Ось X — время каждой свечи в МСК.\n"
        f"Период графика: {period_start:%d.%m.%Y %H:%M} - {period_end:%d.%m.%Y %H:%M} МСК.\n"
        "Каждый цветной блок соответствует одной календарной дате в данных MOEX. "
        "Внутри блока показаны только доступные часовые свечи; разрыв линии означает отсутствие свечей между днями."
    )
    await _finish_progress(progress, update, "График готов, отправляю изображение ниже.", _main_keyboard())
    if update.callback_query:
        sent = await update.callback_query.message.reply_photo(photo=image, caption=caption, reply_markup=_main_keyboard())
        _remember_message(context, sent)
    elif update.message:
        sent = await update.message.reply_photo(photo=image, caption=caption, reply_markup=_main_keyboard())
        _remember_message(context, sent)


async def backtest(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ticker = context.args[0].upper() if context.args else _selected_ticker(context)
    await _send_backtest(update, context, ticker)


async def _send_backtest(update: Update, context: ContextTypes.DEFAULT_TYPE, ticker: str) -> None:
    profile_name = _selected_profile(context)
    backtest_start, backtest_end = _default_backtest_window()
    progress = await _show_progress(
        update,
        context,
        (
            f"Запускаю бэктест по {ticker}...\n"
            f"Профиль: {PROFILE_LABELS.get(profile_name, profile_name)}. "
            "Это тяжёлая операция: модель прогоняется по историческому периоду."
        ),
    )
    try:
        data = await _api_get(
            f"/backtest/{ticker}",
            params={"start": backtest_start, "end": backtest_end, "profile": profile_name},
            timeout=180,
        )
    except httpx.HTTPStatusError as exc:
        await _finish_progress(
            progress,
            update,
            _api_failed_message(f"Бэктест для {ticker} недоступен", exc),
            _main_keyboard(),
        )
        return
    except httpx.HTTPError as exc:
        logger.exception("Backtest request failed")
        await _finish_progress(progress, update, _api_unavailable_message(exc), _main_keyboard())
        return

    period_start = data.get("period_start", backtest_start)
    period_end = data.get("period_end", backtest_end)
    text = (
        f"Бэктест стратегии: {data['ticker']}\n\n"
        f"ML-профиль: {PROFILE_LABELS.get(data.get('profile', profile_name), data.get('profile', profile_name))}\n"
        f"Период: {period_start} - {period_end}\n"
        f"Модель: {data['model_id']} ({data['label']})\n"
        "Стратегия: покупка при BUY-сигнале модели, выход при SELL-сигнале или в конце периода, комиссия 0.1%.\n\n"
        f"Cumulative Return: {data['cumulative_return']:.2%}\n"
        f"Sharpe Ratio: {data['sharpe_ratio']:.3f}\n"
        f"Max Drawdown: {data['max_drawdown']:.2%}\n"
        f"Win Rate: {data['win_rate']:.2%}\n"
        f"Количество сделок: {data['trades']}"
    )
    await _finish_progress(progress, update, text, _main_keyboard())


async def mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    selected = context.args[0].lower() if context.args else "balanced"
    await _set_mode(update, context, selected)


async def profile(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    selected = context.args[0].lower() if context.args else "balanced"
    await _set_profile(update, context, selected)


async def _set_mode(update: Update, context: ContextTypes.DEFAULT_TYPE, selected: str) -> None:
    if selected not in STRATEGY_THRESHOLDS:
        await _reply_or_edit(update, "Доступные режимы: conservative, balanced, aggressive", _mode_keyboard())
        return
    context.user_data["mode"] = selected
    buy_threshold, sell_threshold = STRATEGY_THRESHOLDS[selected]
    text = (
        f"{_selection_summary(context)}\n\n"
        f"Режим риска переключён: {MODE_LABELS[selected]}.\n\n"
        f"BUY от {buy_threshold:.0%}, SELL до {sell_threshold:.0%}.\n"
        "Режим влияет на пользовательскую интерпретацию прогноза в боте, сама ML-модель остаётся той же."
    )
    await _reply_or_edit(update, text, _main_keyboard(), context=context)


async def _set_profile(update: Update, context: ContextTypes.DEFAULT_TYPE, selected: str) -> None:
    if selected not in PROFILE_LABELS:
        await _reply_or_edit(update, "Доступные ML-профили: balanced, roc", _profile_keyboard())
        return
    profile_settings = get_model_profile(selected)
    context.user_data["profile"] = selected
    text = (
        f"{_selection_summary(context)}\n\n"
        f"ML-профиль переключён: {PROFILE_LABELS[selected]}.\n\n"
        f"Горизонт: {_forecast_horizon_text(selected)}.\n"
        f"Цель: {_forecast_target_text(selected)}.\n"
        f"Смысл профиля: {profile_settings.description}"
    )
    await _reply_or_edit(update, text, _main_keyboard(), context=context)


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    progress = await _show_progress(
        update,
        context,
        "Проверяю статус моделей...\nСмотрю активные версии и метрики в registry.",
    )
    try:
        data = await _api_get("/status")
    except httpx.HTTPStatusError as exc:
        await _finish_progress(progress, update, _api_failed_message("Не удалось получить статус моделей", exc), _main_keyboard())
        return
    except httpx.HTTPError as exc:
        logger.exception("API status request failed")
        await _finish_progress(progress, update, _api_unavailable_message(exc), _main_keyboard())
        return

    lines = ["Статус обученных моделей\n"]
    for ticker, payload in data["latest_models"].items():
        lines.append(f"{ticker}:")
        for profile_name, profile_payload in payload.items():
            active = profile_payload["active"]
            if active:
                metrics = active["metrics"]
                trained_at = pd.Timestamp(active["trained_at"]).tz_convert(MARKET_TZ)
                lines.append(
                    f"  {PROFILE_LABELS.get(profile_name, profile_name)}: active от {trained_at:%d.%m.%Y %H:%M} МСК, "
                    f"ROC AUC={metrics.get('roc_auc', 0):.3f}, F1={metrics.get('f1', 0):.3f}"
                )
            else:
                lines.append(f"  {PROFILE_LABELS.get(profile_name, profile_name)}: активной модели нет")
    await _finish_progress(progress, update, "\n".join(lines), _main_keyboard())


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or query.data is None:
        return
    await query.answer()
    kind, value = query.data.split(":", maxsplit=1)
    from_photo_message = bool(query.message and query.message.photo)

    if kind == "menu" and value == "main":
        await _show_home(update, context)
    elif from_photo_message and kind == "menu" and value == "ticker":
        await _reply_or_edit(update, "Выберите акцию из доступных инструментов:", _ticker_keyboard())
    elif from_photo_message and kind == "menu" and value == "profile":
        await _reply_or_edit(update, "Выберите ML-профиль модели:", _profile_keyboard())
    elif from_photo_message and kind == "menu" and value == "mode":
        await _reply_or_edit(update, "Выберите режим риска:", _mode_keyboard())
    elif from_photo_message and kind == "ticker":
        context.user_data["ticker"] = value
        await _reply_or_edit(update, f"{_selection_summary(context)}\n\nАкция выбрана: {value}", _main_keyboard())
    elif kind == "menu" and value == "ticker":
        await query.edit_message_text("Выберите акцию из доступных инструментов:", reply_markup=_ticker_keyboard())
    elif kind == "menu" and value == "profile":
        await query.edit_message_text("Выберите ML-профиль модели:", reply_markup=_profile_keyboard())
    elif kind == "menu" and value == "mode":
        await query.edit_message_text("Выберите режим риска:", reply_markup=_mode_keyboard())
    elif kind == "ticker":
        context.user_data["ticker"] = value
        await query.edit_message_text(f"{_selection_summary(context)}\n\nАкция выбрана: {value}", reply_markup=_main_keyboard())
    elif kind == "profile":
        await _set_profile(update, context, value)
    elif kind == "mode":
        await _set_mode(update, context, value)
    elif kind == "action" and value == "predict":
        await _send_prediction(update, context, _selected_ticker(context))
    elif kind == "action" and value == "price":
        await _send_price(update, context, _selected_ticker(context))
    elif kind == "action" and value == "chart":
        await _send_chart(update, context, _selected_ticker(context))
    elif kind == "action" and value == "backtest":
        await _send_backtest(update, context, _selected_ticker(context))
    elif kind == "action" and value == "status":
        await status(update, context)
    elif kind == "action" and value == "clear":
        await clear_chat(update, context)


def build_application() -> Application:
    if not settings.telegram_bot_token or settings.telegram_bot_token == "replace-me":
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN in .env before starting the bot")
    builder = Application.builder().token(settings.telegram_bot_token)
    application = builder.build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("clear", clear_chat))
    application.add_handler(CommandHandler("predict", predict))
    application.add_handler(CommandHandler("price", price))
    application.add_handler(CommandHandler("chart", chart))
    application.add_handler(CommandHandler("backtest", backtest))
    application.add_handler(CommandHandler("mode", mode))
    application.add_handler(CommandHandler("profile", profile))
    application.add_handler(CommandHandler("status", status))
    application.add_handler(CallbackQueryHandler(on_button))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, fallback_menu))
    application.add_error_handler(_handle_bot_error)
    return application


def main() -> None:
    application = build_application()
    application.run_polling()


if __name__ == "__main__":
    main()
