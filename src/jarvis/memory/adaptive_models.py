import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, Boolean
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class UsageEvent(Base):
    __tablename__ = 'usage_events'
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    action_type = Column(String)  # 'open_app', 'voice_command', etc.
    target = Column(String)       # 'vscode', 'search', etc.
    context = Column(JSON, nullable=True)

class UserPreference(Base):
    __tablename__ = 'user_preferences'
    id = Column(Integer, primary_key=True, autoincrement=True)
    key = Column(String, unique=True)    # 'response_style', 'language_preference'
    value = Column(String)               # 'short', 'hinglish'
    confidence = Column(Float, default=1.0)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

class Routine(Base):
    __tablename__ = 'routines'
    id = Column(Integer, primary_key=True, autoincrement=True)
    day_of_week = Column(Integer)        # 0-6
    time_window_start = Column(String)   # '09:00'
    time_window_end = Column(String)     # '10:00'
    action_pattern = Column(JSON)        # List of ordered actions
    confidence = Column(Float)
    occurrences = Column(Integer, default=5)
    last_detected = Column(DateTime, default=datetime.datetime.utcnow)

class PersistentMemory(Base):
    __tablename__ = 'persistent_memory'
    id = Column(Integer, primary_key=True, autoincrement=True)
    category = Column(String)            # 'relationship', 'project', 'fact'
    fact = Column(String)
    learned_at = Column(DateTime, default=datetime.datetime.utcnow)

class SuggestionLog(Base):
    __tablename__ = 'suggestion_logs'
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    suggestion = Column(String)
    user_accepted = Column(Boolean, nullable=True)
