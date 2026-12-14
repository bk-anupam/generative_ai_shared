# CampusOS AI | Mega AI Builderthon

## Ready-to-paste description

Students lose time working out whether a broken chair, Wi-Fi outage or maintenance issue belongs in a helpdesk email, a hostel portal or another department's queue. CampusOS AI gives them a single place to report it. Upload a photo or describe the issue, confirm the location, and review an editable complaint with campus guidance citations. A local Gemma 3 model analyzes the evidence while versioned campus rules choose the responsible department. Only student approval creates the internal work order. Staff can request clarification, post progress and upload repair evidence. The student then confirms the repair or reopens the report. CampusOS demonstrates a working photo-to-resolution workflow with private evidence, role-based portals and logged background AI execution. The directory is synthetic and impact has yet to be measured in a pilot.

**Repository** [CampusOS-Agent on campusos-ai](https://github.com/Anshupadhyay1419/CampusOS-Agent/tree/campusos-ai)

**Organizer form** [Submit project](https://mega-ai-builderthon.vercel.app/submit)

Run the prototype with the [README instructions](README.md#run-locally). The organizer requires team details and a YouTube or Google Drive video URL viewable by anyone with the link. A hosted application URL is optional. The form shows a repository-root URL format. If it rejects branch URLs, enter https://github.com/Anshupadhyay1419/CampusOS-Agent and paste the branch-specific link in the solution field so reviewers can open the evaluated code.

## Demo video and hosting

The recorded competition demo runs **2:30** at 1920?1080 with English narration
and subtitles. It combines a Playwright interaction, earlier application
captures from the local Gemma run, and a labelled simulated repair workflow.
[Download the demo MP4](submission/CampusOS_AI_Demo.mp4) or read the
[narration](submission/narration.txt) and [subtitles](submission/subtitles.srt).
The organizer form still requires a YouTube or Google Drive video URL and team details.

The [Vercel frontend preview](https://campusos-agent-frontend.vercel.app)
serves the landing page and three role sign-in pages. Its backend health check
returned HTTP 404 when rechecked for the zero-cost checkpoint. The GitHub demo video page returned HTTP 200. Use the local setup for the
full workflow.

## 75-second live demo script

| Time | Show | Say |
|---|---|---|
| 0-10 s | Student portal | A student should not need to know which campus office is responsible before reporting a broken chair or Wi-Fi outage. |
| 10-25 s | Upload the licensed chair photo and show a completed analysis | CampusOS sends the photo to a local Gemma model in the background. The model suggests the issue and explains what it can see. |
| 25-40 s | Confirm the room, review Facilities and open guidance citations | Verified location and campus rules select Facilities. Campus guidance informs an editable complaint. I approve the exact message before it moves to the department. |
| 40-57 s | Facilities queue, work order and completion photo | Staff can see the assigned complaint, update progress and ask the student to review the repair. |
| 57-70 s | Student incident and Agent Studio | AI comparison is advisory. The student decides whether to confirm or reopen. Agent Studio shows the review stages that actually ran. |
| 70-75 s | Repository and closing title | This runs locally with a synthetic directory. We would measure time to assignment and repair in a campus pilot. |

Use an edit or a clearly labelled time skip during model inference to stay within the organizer's three-minute limit. Keep the live and test-provider demonstrations clearly identified.
