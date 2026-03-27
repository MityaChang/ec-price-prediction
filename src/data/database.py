import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

load_dotenv()


def get_db_url():
    user = os.getenv("POSTGRES_USER", "ec_user")
    password = os.getenv("POSTGRES_PASSWORD", "ec_password_123")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "ec_transactions")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def get_engine():
    return create_engine(get_db_url())


def get_session():
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()
