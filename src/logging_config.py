import logging
from loguru import logger
from rich.logging import RichHandler


def setup_logging(
    log_file: str | None = None,
    backup_count: int = 5,
    console_level: str | None = "INFO",
    file_level: str = "DEBUG",
):
    """
    Configures Loguru to output beautifully to the Rich console 
    and output serialized JSONL to rotating files.
    """

    if log_file is None:
        log_file = "logs/sodik_{time:YYYYMMDD-HHmmss}.jsonl"

    # 1. Remove Loguru's default standard output handler
    logger.remove()

    # 2. Define how the console message should be formatted
    def rich_console_format(record):
        s_name = record["extra"].get("sample_name")
        if s_name:
            # Use {{message}} so the f-string outputs literal "{message}"
            # for Loguru to fill in safely.
            return f"[S={s_name.split('.')[0]}] {{message}}"

        # Return the literal string "{message}"
        return "{message}"
    if console_level is not None:
        # 3. Add Rich Console Handler
        # We turn off Rich's default time/path since Loguru/Rich integration handles it best
        # when we just pass the pure message through.
        logger.add(
            RichHandler(rich_tracebacks=True, markup=True,
                        show_path=False, show_time=False),
            format=rich_console_format,
            level=console_level
        )

    # 4. Add JSONL File Handler with rotation/retention
    logger.add(
        log_file,
        # rotation=f"{max_mb} MB",
        retention=backup_count,
        serialize=True,  # This tells Loguru to write raw JSON out of the box!
        level=file_level
    )

    # 5. Mute noisy standard library loggers (like numba/matplotlib)
    logging.getLogger('numba').setLevel(logging.WARNING)
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
