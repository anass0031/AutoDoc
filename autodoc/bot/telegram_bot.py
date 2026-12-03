"""Telegram bot (aiogram 3): wiring of the commands to ``BotLogic``.

    TELEGRAM_BOT_TOKEN=... AUTODOC_BOT_SECRET=... python -m autodoc.bot.telegram_bot

Commands: /start /ask /analyze /history /tickets /create_ticket /approve /cancel
A photo sent with a caption is analysed (/analyze); a caption starting with /create_ticket AA-123-AA
prepares a repair-order draft from the photo.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import sys

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from autodoc.bot.logic import HELP, BotLogic, Reply

log = logging.getLogger("autodoc.bot")


def _markup(reply: Reply) -> InlineKeyboardMarkup | None:
    if not reply.buttons:
        return None
    return InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text=t, callback_data=d)] for t, d in reply.buttons])


def build_dispatcher(logic: BotLogic) -> Dispatcher:
    dp = Dispatcher()

    async def run(fn, *args, **kw) -> Reply:
        return await asyncio.to_thread(fn, *args, **kw)   # the API client is synchronous

    async def send(message: Message, reply: Reply) -> None:
        await message.answer(reply.text, reply_markup=_markup(reply))

    @dp.message(CommandStart())
    async def start(message: Message):
        await send(message, await run(logic.start, message.from_user.id))

    @dp.message(Command("help"))
    async def help_(message: Message):
        await message.answer(HELP)

    @dp.message(Command("ask"))
    async def ask(message: Message, command: CommandObject):
        await message.answer("🔎 Recherche dans les notices…")
        await send(message, await run(logic.ask, message.from_user.id, command.args or ""))

    @dp.message(Command("history"))
    async def history(message: Message, command: CommandObject):
        await send(message, await run(logic.history, message.from_user.id, command.args or ""))

    @dp.message(Command("tickets"))
    async def tickets(message: Message, command: CommandObject):
        await send(message, await run(logic.tickets, message.from_user.id, command.args or ""))

    @dp.message(Command("create_ticket"))
    async def create_ticket(message: Message, command: CommandObject):
        await message.answer("📝 Préparation du brouillon…")
        await send(message, await run(logic.create_ticket, message.from_user.id, command.args or ""))

    @dp.message(Command("approve"))
    async def approve(message: Message, command: CommandObject):
        await send(message, await run(logic.show_for_approval, message.from_user.id, command.args or ""))

    @dp.message(Command("cancel"))
    async def cancel(message: Message, command: CommandObject):
        await send(message, await run(logic.cancel, message.from_user.id, command.args or ""))

    @dp.message(Command("analyze"))
    async def analyze_without_photo(message: Message):
        await message.answer("Envoyez la photo du tableau de bord avec votre question en légende.")

    @dp.message(F.photo)
    async def photo(message: Message, bot: Bot):
        buf = io.BytesIO()
        await bot.download(message.photo[-1], destination=buf)
        caption = (message.caption or "").strip()
        await message.answer("📷 Analyse de la photo et recherche dans les notices… (environ 1 minute)")
        if caption.startswith("/create_ticket"):
            reply = await run(logic.create_ticket, message.from_user.id, caption[len("/create_ticket"):], buf.getvalue())
        else:
            question = caption.removeprefix("/analyze").strip() or "Que signifie ce voyant ?"
            reply = await run(logic.ask, message.from_user.id, question, image=buf.getvalue())
        await send(message, reply)

    @dp.callback_query(F.data)
    async def button(cb: CallbackQuery):
        await cb.answer()
        reply = await run(logic.on_button, cb.from_user.id, cb.data)
        await cb.message.answer(reply.text, reply_markup=_markup(reply))

    return dp


async def _main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    secret = os.environ.get("AUTODOC_BOT_SECRET")
    if not token or not secret:
        raise SystemExit("TELEGRAM_BOT_TOKEN and AUTODOC_BOT_SECRET must be set")
    logic = BotLogic(os.environ.get("AUTODOC_API_URL", "http://localhost:8000"), secret)
    bot = Bot(token)
    await build_dispatcher(logic).start_polling(bot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(asyncio.run(_main()))
