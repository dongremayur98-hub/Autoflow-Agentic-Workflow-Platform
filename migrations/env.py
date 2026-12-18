from logging.config import fileConfig

from sqlalchemy import create_engine

from alembic import context
from autoflow.config import DATABASE_URL
from autoflow.models import Base, include_in_migrations

config = context.config

# Callers that own logging (tests, the app) set configure_logger=False: fileConfig replaces the root handlers.
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Alembic is a command-line tool, so it uses a sync engine; "async everywhere" doesn't apply.
engine = create_engine(DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1))

with engine.connect() as connection:
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        include_object=include_in_migrations,
    )
    with context.begin_transaction():
        context.run_migrations()

engine.dispose()
