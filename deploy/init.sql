-- Only runs on the empty data volume of the isolated Compose project.
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
\getenv app_password VIDEOMIND_DOCKER_DB_PASSWORD
CREATE ROLE videomind LOGIN PASSWORD :'app_password';
GRANT CONNECT, CREATE ON DATABASE videomind TO videomind;
