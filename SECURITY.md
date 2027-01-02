# Security policy

## Reporting a vulnerability

**Please don't report a vulnerability in a public issue.** Use GitHub's private reporting instead: open the
**Security** tab of this repository and choose **Report a vulnerability**. Only the maintainer can see the
report.

A good report says

- what is affected: an endpoint, a module or the live demo, with the version or commit;
- how to reproduce it, using only data that you created;
- what an attacker could do with it.

One person maintains this project. You can expect a reply within a week, a plan for the fix and its
publication, and credit in the release notes if you want it.

## Supported versions

Only the latest version gets security fixes. They go into `main` and are deployed to the demo from there.

## Scope

**In scope:** the code in this repository, and the public demo at https://scrag-web.onrender.com and
https://scrag-api.onrender.com. For example:

- access to the documents, history or jobs of another session;
- a way around the operator's authentication;
- text in a document that makes the agent use a sensitive tool;
- secrets in responses or logs;
- uploads that exceed their limits.

**Out of scope:**

- denial of service and load tests against the demo;
- reaching the demo's rate limits or its daily limit, which is expected;
- vulnerabilities in Groq, Render, Neon or GitHub, which should be reported there;
- missing headers and similar suggestions without a demonstrated effect. An ordinary issue is welcome for
  those.

## Testing the demo

- Use only sessions and data that you created.
- Don't use scanners or high request rates. Run SCRAG on your own machine for that.
- Don't upload personal data. Uploads are deleted within 24 hours, but the demo is public.

Research in good faith that follows these rules is welcome, and the maintainer won't take action against it.

## How SCRAG is protected

- The [threat model](docs/threat-model.md) lists the threats, the controls with their tests, and what remains.
- [Configuration](docs/configuration.md#api-server) explains how to protect your own server.
- Decision records [0008](docs/decisions/0008-postgres-persistence-design.md) and
  [0011](docs/decisions/0011-security-hardening.md) explain the design of sessions, uploads, tools and limits.
