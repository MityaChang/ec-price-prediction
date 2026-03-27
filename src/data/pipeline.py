import os
import requests
import logging
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import text
from src.data.database import get_engine

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# URA API endpoints
TOKEN_URL = "https://eservice.ura.gov.sg/uraDataService/insertNewToken/v1"
DATA_URL = "https://eservice.ura.gov.sg/uraDataService/invokeUraDS/v1"


def get_ura_token():
    """
    Step 1: Get daily token from URA.
    Token is valid for the whole day.
    """
    access_key = os.getenv("ACCESS_KEY")
    if not access_key:
        raise ValueError("ACCESS_KEY not found in .env file")

    headers = {
        "AccessKey": access_key,
        "User-Agent": "Mozilla/5.0",
    }
    response = requests.get(TOKEN_URL, headers=headers)

    # show what the API returned
    logger.info(f"Token API status code: {response.status_code}")
    logger.info(f"Token API response text: '{response.text[:200]}'")

    response.raise_for_status()

    if not response.text.strip():
        raise Exception("URA API returned empty response. Check your AccessKey.")

    data = response.json()
    if data.get("Status") != "Success":
        raise Exception(f"Token request failed: {data.get('Message')}")

    token = data["Result"]
    logger.info("Got URA token successfully.")
    return token


def fetch_batch(access_key, token, batch_num):
    
    #    Fetch one batch of property transaction data. There are 4 batches split by postal districts.
    
    headers = {
        "AccessKey": access_key,
        "Token": token,
        "User-Agent": "Mozilla/5.0",
    }
    params = {
        "service": "PMI_Resi_Transaction",
        "batch": str(batch_num)
    }

    response = requests.get(DATA_URL, headers=headers, params=params)

    logger.info(f"Batch {batch_num} status code: {response.status_code}")
    logger.info(f"Batch {batch_num} response text: '{response.text[:200]}'")

    response.raise_for_status()

    if not response.text.strip():
        raise Exception(f"Batch {batch_num} returned empty response.")

    data = response.json()
    if data.get("Status") != "Success":
        raise Exception(f"Batch {batch_num} failed: {data}")

    return data.get("Result", [])


def parse_contract_date(mmyy_str):
    
   # Parse URA contract date format
    
    if not mmyy_str or len(mmyy_str) != 4:
        return None
    try:
        month = int(mmyy_str[:2])
        year = int("20" + mmyy_str[2:])
        return datetime(year, month, 1).date()
    except (ValueError, IndexError):
        return None


def filter_ec_transactions(projects_list):
    
    #Filter only Executive Condominium transactions.
    ec_data = []

    for project in projects_list:
        project_name = project.get("project", "Unknown")
        street = project.get("street", "")
        market_segment = project.get("marketSegment", "")
        x_coord = project.get("x")
        y_coord = project.get("y")

        transactions = project.get("transaction", [])
        ec_transactions = [
            t for t in transactions
            if t.get("propertyType") == "Executive Condominium"
        ]

        if ec_transactions:
            ec_data.append({
                "project_name": project_name,
                "street": street,
                "market_segment": market_segment,
                "x_coord": x_coord,
                "y_coord": y_coord,
                "transactions": ec_transactions
            })

    return ec_data


def store_data(engine, ec_data):
    #Store filtered EC data into Postgres.

    with engine.connect() as conn:
        for project in ec_data:
            # Insert or get project
            result = conn.execute(
                text("""
                    INSERT INTO projects (project_name, street, market_segment, x_coord, y_coord)
                    VALUES (:name, :street, :segment, :x, :y)
                    ON CONFLICT (project_name) DO UPDATE SET
                        street = EXCLUDED.street,
                        market_segment = EXCLUDED.market_segment,
                        x_coord = EXCLUDED.x_coord,
                        y_coord = EXCLUDED.y_coord
                    RETURNING id
                """),
                {
                    "name": project["project_name"],
                    "street": project["street"],
                    "segment": project["market_segment"],
                    "x": project["x_coord"],
                    "y": project["y_coord"]
                }
            )
            project_id = result.fetchone()[0]

            # Insert transactions
            for t in project["transactions"]:
                contract_date_parsed = parse_contract_date(t.get("contractDate"))

                conn.execute(
                    text("""
                        INSERT INTO transactions
                        (project_id, property_type, district, tenure, type_of_sale,
                         no_of_units, price, nett_price, area, type_of_area,
                         floor_range, contract_date, contract_date_parsed)
                        VALUES
                        (:project_id, :prop_type, :district, :tenure, :sale_type,
                         :units, :price, :nett_price, :area, :area_type,
                         :floor_range, :contract_date, :date_parsed)
                    """),
                    {
                        "project_id": project_id,
                        "prop_type": t.get("propertyType"),
                        "district": t.get("district"),
                        "tenure": t.get("tenure"),
                        "sale_type": t.get("typeOfSale"),
                        "units": t.get("noOfUnits", 1),
                        "price": t.get("price"),
                        "nett_price": t.get("nettPrice"),
                        "area": t.get("area"),
                        "area_type": t.get("typeOfArea"),
                        "floor_range": t.get("floorRange"),
                        "contract_date": t.get("contractDate"),
                        "date_parsed": contract_date_parsed
                    }
                )

        conn.commit()


def run_pipeline():
    logger.info("Starting URA data pipeline...")

    # Step 1: Get token
    token = get_ura_token()
    access_key = os.getenv("ACCESS_KEY")

    # Step 2: Fetch all 4 batches
    all_projects = []
    for batch in range(1, 5):
        logger.info(f"Fetching batch {batch}/4...")
        projects = fetch_batch(access_key, token, batch)
        all_projects.extend(projects)
        logger.info(f"  Got {len(projects)} projects from batch {batch}")

    logger.info(f"Total projects fetched: {len(all_projects)}")

    # Step 3: Filter EC only
    ec_data = filter_ec_transactions(all_projects)
    total_ec_txns = sum(len(p["transactions"]) for p in ec_data)
    logger.info(f"EC projects: {len(ec_data)}, EC transactions: {total_ec_txns}")

    # Step 4: Store in database
    engine = get_engine()
    store_data(engine, ec_data)
    logger.info("Data stored successfully!")

    return {
        "total_projects_fetched": len(all_projects),
        "ec_projects": len(ec_data),
        "ec_transactions": total_ec_txns
    }


if __name__ == "__main__":
    result = run_pipeline()
    print(f"\nPipeline complete!")
    print(f"EC Projects: {result['ec_projects']}")
    print(f"EC Transactions: {result['ec_transactions']}")
