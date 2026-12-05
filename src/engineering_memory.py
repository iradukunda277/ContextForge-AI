BASE = """
MERGE (p:Problem {id: 'P003'})
SET p.name = 'Demo parser error'
MERGE (s:Solution {id: 'S003'})
SET s.name = 'Apply parser fix'
MERGE (c:Component {name: 'demo-parser'})
MERGE (p)-[:HAS_SOLUTION]->(s)
MERGE (s)-[:REQUIRES]->(c)
"""

ENVIRONMENT = """
MATCH (c:Component {name: 'demo-parser'})
MERGE (env:Environment {id: $env_id})
MERGE (v:ComponentVersion {
    component: 'demo-parser',
    version: $version
})
MERGE (env)-[:HAS_COMPONENT]->(v)
MERGE (v)-[:VERSION_OF]->(c)
"""

ATTEMPT = """
MATCH (p:Problem {id: 'P003'})
MATCH (s:Solution {id: 'S003'})
MATCH (env:Environment {id: $env_id})
MERGE (a:Attempt {id: $attempt_id})
MERGE (r:Result {id: $result_id})
SET r.status = $status
MERGE (e:Evidence {id: $evidence_id})
SET e.status = $status, e.synthetic = true
MERGE (a)-[:FOR_PROBLEM]->(p)
MERGE (a)-[:USED_SOLUTION]->(s)
MERGE (a)-[:RAN_UNDER]->(env)
MERGE (a)-[:PRODUCED]->(r)
MERGE (r)-[:VERIFIED_BY]->(e)
"""

RETRIEVE = """
MATCH (p:Problem {id: $problem_id})
      -[:HAS_SOLUTION]->(s:Solution)
MATCH (s)-[:REQUIRES]->(c:Component)
MATCH (a:Attempt)-[:FOR_PROBLEM]->(p)
MATCH (a)-[:USED_SOLUTION]->(s)
MATCH (a)-[:RAN_UNDER]->(env:Environment)
MATCH (env)-[:HAS_COMPONENT]->(v:ComponentVersion)
MATCH (v)-[:VERSION_OF]->(c)
MATCH (a)-[:PRODUCED]->(r:Result)
MATCH (r)-[:VERIFIED_BY]->(e:Evidence)
RETURN s.id AS solution,
       a.id AS attempt,
       env.id AS environment,
       c.name AS component,
       v.version AS version,
       r.status AS result,
       e.id AS evidence,
       e.status AS evidence_status,
       e.synthetic AS synthetic
ORDER BY a.id
"""


def seed_demo(db):
    db.execute(BASE)

    for env_id, version in [
        ("ENV-A", "1.0"),
        ("ENV-B", "2.0"),
        ("ENV-C", "3.0")
    ]:
        db.execute(ENVIRONMENT, {
            "env_id": env_id,
            "version": version
        })

    for number, env_id, status in [
        ("1", "ENV-A", "passed"),
        ("2", "ENV-B", "failed")
    ]:
        db.execute(ATTEMPT, {
            "env_id": env_id,
            "attempt_id": "A003-" + number,
            "result_id": "R003-" + number,
            "evidence_id": "E003-" + number,
            "status": status
        })


def retrieve_experiences(db, problem_id):
    return db.execute(
        RETRIEVE,
        {"problem_id": problem_id}
    ).fetchall()
