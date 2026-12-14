"""Run durable CampusOS draft analysis jobs from PostgreSQL."""

import logging
import time

from app.core.database import SessionLocal
from app.integrations.ai_providers.factory import get_ai_provider
from app.modules.campus_operations.drafts import run_next_analysis


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    while True:
        try:
            with SessionLocal() as session:
                provider = get_ai_provider()
                writing = run_next_analysis(session, provider, slot="writing_job")
                if run_next_analysis(session, provider) or writing:
                    continue
        except Exception as exc:
            logging.getLogger(__name__).error(
                "Campus analysis worker error (%s)", type(exc).__name__
            )
        time.sleep(2)


if __name__ == "__main__":
    main()
