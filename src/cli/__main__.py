import click
import sys

from .cli_app_flags import main as flags_main
from .cli_app_interactive import main
from .settings import CLISettings, SETTINGS_FILE

from logging_config import setup_logging


def run():
    settings = CLISettings().load(SETTINGS_FILE)
    interactive_mode = len(sys.argv) == 1
    setup_logging(console_level=None if interactive_mode else settings.log_level)

    try:
        if interactive_mode:
            main()
        else:
            flags_main(standalone_mode=True)
    except click.Abort:
        click.echo("Exiting...")


if __name__ == "__main__":
    run()
