create database customers_db;
use customers_db;

select * from customers;

SELECT * from issues;

-- Run this once in your customers_db to create the issues table
-- mysql -u root -p customers_db < create_issue_table.sql

USE customers_db;

CREATE TABLE IF NOT EXISTS issues (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    customer_id  INT           NULL,          -- FK to customers.id (optional)
    name         VARCHAR(255)  NOT NULL,
    issue        VARCHAR(100)  NOT NULL,
    query_text   TEXT          NOT NULL,
    created_at   DATETIME      DEFAULT CURRENT_TIMESTAMP
);

-- Optional: foreign key if your customers table has an id column
-- ALTER TABLE issues
--   ADD CONSTRAINT fk_issues_customer
--   FOREIGN KEY (customer_id) REFERENCES customers(id)
--   ON DELETE SET NULL;

SELECT 'issues table created successfully' AS status;