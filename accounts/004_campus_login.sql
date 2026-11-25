ALTER TABLE interviewmate.users
    ALTER COLUMN phone_e164 DROP NOT NULL,
    ALTER COLUMN wechat_open_id DROP NOT NULL,
    ADD COLUMN username varchar(150) UNIQUE,
    ADD COLUMN password varchar(128) NOT NULL DEFAULT '!',
    ADD COLUMN last_login timestamptz,
    ADD COLUMN is_staff boolean NOT NULL DEFAULT false,
    ADD COLUMN is_superuser boolean NOT NULL DEFAULT false;
