"""Generate the controlled synthetic insurance dataset (labeled data_origin='synthetic')."""

from backend.app.database.database import init_db
from backend.app.services.synthetic_data_service import SyntheticDataService


if __name__ == "__main__":
    init_db()
    result = SyntheticDataService().generate_and_seed()
    print("Synthetic dataset generated:", result)
