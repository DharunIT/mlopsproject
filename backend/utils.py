import logging
from datetime import datetime

# In-memory log buffer for real-time log streaming
LOG_BUFFER = []

class MemoryHandler(logging.Handler):
    def emit(self, record):
        log_entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "level": record.levelname,
            "message": self.format(record)
        }
        LOG_BUFFER.append(log_entry)
        if len(LOG_BUFFER) > 500:
            LOG_BUFFER.pop(0)

logger = logging.getLogger("MLOpsPlatform")
logger.setLevel(logging.INFO)
memory_handler = MemoryHandler()
memory_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(memory_handler)

# Also log to console
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(console_handler)

def log_event(message, level="INFO"):
    if level == "ERROR":
        logger.error(message)
    elif level == "WARNING":
        logger.warning(message)
    else:
        logger.info(message)

def get_logs():
    return LOG_BUFFER.copy()

def clear_logs():
    global LOG_BUFFER
    LOG_BUFFER = []
