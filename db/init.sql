-- Database schema for EC ML Assessment
-- Two main tables: projects and transactions

CREATE TABLE IF NOT EXISTS projects (
    id SERIAL PRIMARY KEY,
    project_name VARCHAR(255) NOT NULL,
    street VARCHAR(255),
    market_segment VARCHAR(10),  -- CCR, RCR, OCR
    x_coord NUMERIC,             -- SVY21 x
    y_coord NUMERIC,             -- SVY21 y
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(project_name)
);

CREATE TABLE IF NOT EXISTS transactions (
    id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(id),
    property_type VARCHAR(50) NOT NULL,
    district VARCHAR(10),
    tenure VARCHAR(100),
    type_of_sale VARCHAR(5),        -- 1=New, 2=Sub, 3=Resale
    no_of_units INTEGER DEFAULT 1,
    price NUMERIC NOT NULL,
    nett_price NUMERIC,
    area NUMERIC NOT NULL,           -- sqm
    type_of_area VARCHAR(20),        -- Strata, Land, Unknown
    floor_range VARCHAR(20),
    contract_date VARCHAR(10),       -- mmyy format from API
    contract_date_parsed DATE,       -- parsed into proper date
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for faster queries on EC data
CREATE INDEX IF NOT EXISTS idx_transactions_property_type ON transactions(property_type);
CREATE INDEX IF NOT EXISTS idx_transactions_district ON transactions(district);
CREATE INDEX IF NOT EXISTS idx_transactions_contract_date ON transactions(contract_date_parsed);
CREATE INDEX IF NOT EXISTS idx_transactions_project_id ON transactions(project_id);
