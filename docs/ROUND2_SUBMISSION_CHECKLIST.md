# Round 2 Submission Checklist

This checklist restates the requirements supplied by the team. **The official sample Drive folder remains the authority for exact folder names, file names, the six LINKS.TXT keys, the raw-capture log format, and abstract page order.** Do not infer those from this checklist.

## Drive folder and links

- Name the parent folder exactly `<TeamID>_<TeamName>`.
- Copy the sample folder structure and file names exactly.
- Include a `LINKS.TXT` file. It must contain exactly the six keys used by the sample, each in `KEY=URL` format, with nothing else in the file.
- The supplied guidelines explicitly identify `LIVE_WEB_APP` and `GITHUB_REPO`; confirm the other four key names from the sample rather than guessing.
- Put links only in LINKS.TXT. Do not rely on portal text, video descriptions, or other files as substitutes.

## Abstract PDF

- Mandatory; maximum five pages.
- Page 1 begins with Team ID, team name, and every member's name, college, current year, and programme.
- Follow the official sample abstract PDF's page-by-page guide.
- Ensure all claims match the implementation that is actually shown in the narrated video and hosted demo.

## Raw capture

- Mandatory unedited phone videos recorded by the team in its own space.
- Include `capture_log.csv` in the exact format specified in the sample RAW_CAPTURE README.
- Do not substitute sample assets, public datasets, third-party videos, or generated scenes for the team's original recordings.
- Demonstrate complete room(s), not isolated objects. Only claim multiple rooms or floors if the actual capture and output show them.

## Narrated video

- Mandatory; 3 to 5 minutes.
- Narration must be in a team member's own voice; no AI voice or text-to-speech.
- Cover both the technical approach and a 3D walkthrough.
- Show the same implementation, output, and feature set described in the abstract.

## Web app

- Preferred: a public hosted frontend URL (Vercel, Netlify, GitHub Pages, or equivalent).
- Do not use localhost, ngrok, or Colab links.
- If the team cannot host the app, create the `web_app` folder using the exact structure in the sample and place its Drive link in `LIVE_WEB_APP`.

## GitHub repository

- Public repository; `GITHUB_REPO` must point to the Round 2 branch.
- README must explain setup.
- Include a dependency file, sample data in a test folder, and open-source credits.
- Do not commit API keys, credentials, or tokens.
- Verify licenses and commercial-use terms for code, APIs, pretrained checkpoints, and associated training data.

## Final sharing check

- Set the Drive parent folder and every file inside it to **Anyone with the link can view**.
- Open every LINKS.TXT URL in an incognito/private window and verify it works.
- Submit the Drive parent-folder link through the Techfest portal before the hard deadline.
