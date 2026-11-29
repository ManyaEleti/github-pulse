/*
  Staging model: stg_events

  What does this model do?
    Takes the raw events from Parquet and cleans them up:
    1. Casts created_at from string to proper timestamp
    2. Splits repo_name ("octocat/hello-world") into owner and repo
    3. Renames columns to be clearer (dt → event_date, hr → event_hour)
    4. Adds a loaded_at timestamp so we know when we processed this row

  Why a staging model?
    Raw data is messy — timestamps are strings, columns have unclear
    names, and derived fields (like repo owner) don't exist yet.
    Staging models clean all that up so mart models can focus on
    business logic, not data wrangling.

  Materialization: VIEW (see dbt_project.yml)
    Staging models are views because they're just transformations —
    they don't store data, they compute it on the fly when queried.
    This saves disk space and means the view always reflects the
    latest raw data.
*/

with source as (
    select * from {{ source('raw', 'events') }}
),

cleaned as (
    select
        -- IDs
        id as event_id,
        actor_id,
        repo_id,
        org_id,

        -- Event metadata
        type as event_type,
        action as event_action,

        -- Timestamps: cast string to proper timestamp
        cast(created_at as timestamp) as event_timestamp,
        cast(dt as date) as event_date,
        cast(hr as integer) as event_hour,

        -- Actor (who did it)
        actor_login,

        -- Repository: split "owner/repo" into separate columns
        repo_name as repo_full_name,
        split_part(repo_name, '/', 1) as repo_owner,
        split_part(repo_name, '/', 2) as repo_short_name,

        -- Organization (null for personal repos)
        org_login,

        -- Payload
        payload_size as commit_count,  -- only for PushEvents

        -- Metadata
        current_timestamp as loaded_at

    from source
)

select * from cleaned
