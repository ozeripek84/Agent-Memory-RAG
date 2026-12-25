"""Try the memory from the command line: `agent-memory --help`."""

import argparse
from datetime import datetime
from uuid import uuid4

from . import config, models
from .answer import Assistant
from .arrange import WAYS, notes, text
from .data import Conversation, Message
from .store import Memory


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-memory", description=__doc__)
    parser.add_argument("--user", default="me", help="whose memory it is")
    parser.add_argument("--way", default="timed", choices=WAYS, help="how the past is searched")
    parser.add_argument(
        "--date", type=datetime.fromisoformat, default=datetime.now(), help="as if today were 2026-05-31"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("say", help="tell it something").add_argument("text")
    commands.add_parser("ask", help="ask it something (needs a model)").add_argument("question")
    commands.add_parser("look", help="show what the model would get to read (needs no model)").add_argument("question")
    commands.add_parser("facts", help="list the facts, also those that are no longer true")
    commands.add_parser("forget", help="forget a message and all that came from it").add_argument("message")
    args = parser.parse_args()

    memory = Memory(config.CACHE / "memory", url=config.QDRANT_URL)
    try:
        run(args, memory)
    except models.ModelError as error:
        parser.exit(1, f"{error}\n")
    finally:
        memory.db.close()


def run(args: argparse.Namespace, memory: Memory) -> None:
    match args.command:
        case "say":
            name = f"{args.user}/{uuid4().hex[:8]}"
            memory.remember(args.user, Conversation(name, args.date, [Message(f"{name}/0", "user", args.text)]))
            show(memory, args.user, name)
        case "facts":
            show(memory, args.user)
        case "look":
            found = notes(memory, args.user, args.question, args.date, args.way)
            print(text(found, args.way, args.date) or "nothing")
        case "ask":
            answer = Assistant(memory, models.connect(), config.CACHE, args.way).ask(
                args.user, args.question, args.date
            )
            print(answer.text)
            for n in answer.notes[:5]:
                print(f"  [{n.at:%Y-%m-%d}] {n.text}")
        case "forget":
            print(Assistant(memory, None, config.CACHE).forget(args.user, {args.message}))


def show(memory: Memory, user: str, conversation: str = "") -> None:
    for n in memory.records(user, kind="fact"):
        if n.sources[0].startswith(conversation):
            print(f"{n.at:%Y-%m-%d}  {'' if n.valid else 'no longer true: '}{n.text}  ({', '.join(n.sources)})")
