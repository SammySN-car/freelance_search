"""Imports the get_settings function from the local config module. This allows the main module to access the settings defined within the configuration file. The module relies on this import to retrieve necessary operational parameters."""
from .config import get_settings
from .discord_bot import create_bot


def main() -> None:
    """Run the Discord bot."""
    settings = get_settings()
    create_bot(settings).run(settings.discord_token)


if __name__ == "__main__":
    main()
