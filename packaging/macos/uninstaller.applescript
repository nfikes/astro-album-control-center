-- Uninstall Astro Album Control Center.app (built by build_app.sh with osacompile).
-- Sits next to the app in /Applications/Astro Album Control Center/. Moves the app folder to the Trash and keeps
-- the library (photos, settings, logs) in ~/Library/Application Support/Astro Album Control Center.
use AppleScript version "2.4"
use framework "Foundation"
use scripting additions

property appName : "Astro Album Control Center"
property appID : "io.github.nfikes.astro-album-control-center"

on run
	set mePath to POSIX path of (path to me) -- ".../Uninstall Astro Album Control Center.app/"
	if mePath ends with "/" then set mePath to text 1 thru -2 of mePath
	set parentPath to do shell script "dirname " & quoted form of mePath
	set parentName to do shell script "basename " & quoted form of parentPath
	set appPath to parentPath & "/" & appName & ".app"
	set libPath to (POSIX path of (path to home folder)) & "Library/Application Support/" & appName

	-- What goes: the whole "Astro Album Control Center" folder when we are inside it, else just the app and this uninstaller
	if parentName is appName then
		set targets to {parentPath}
		set whatText to "the folder " & parentPath
	else
		set targets to {appPath, mePath}
		set whatText to appPath
	end if

	set answer to button returned of (display dialog "Uninstall " & appName & "?" & return & return & ¬
		"This moves " & whatText & " to the Trash." & return & return & ¬
		"Your library (photos, settings, logs) is kept in:" & return & libPath ¬
		buttons {"Cancel", "Uninstall"} default button "Cancel" cancel button "Cancel" with icon caution ¬
		with title "Uninstall " & appName)
	if answer is not "Uninstall" then return

	-- Quit the app first if it is running (closing its window also stops its server)
	try
		if application id appID is running then
			tell application id appID to quit
			delay 2
		end if
	end try

	set fm to current application's NSFileManager's defaultManager()
	set failed to {}
	repeat with t in targets
		set u to current application's NSURL's fileURLWithPath:(t as text)
		if (fm's fileExistsAtPath:(t as text)) as boolean then
			set {ok, err} to fm's trashItemAtURL:u resultingItemURL:(missing value) |error|:(reference)
			if not (ok as boolean) then set end of failed to (t as text) & ": " & ((err's localizedDescription()) as text)
		end if
	end repeat

	if failed is {} then
		set msg to appName & " was moved to the Trash." & return & return & ¬
			"Your library is still in:" & return & libPath & return & return & ¬
			"To remove your photos and settings too, move that folder to the Trash yourself."
		set b to button returned of (display dialog msg buttons {"Show Library", "Done"} default button "Done" ¬
			with title "Uninstall " & appName)
		if b is "Show Library" then
			do shell script "mkdir -p " & quoted form of libPath & " && open " & quoted form of libPath
		end if
	else
		set AppleScript's text item delimiters to return
		display dialog "Some items could not be moved to the Trash:" & return & return & (failed as text) & return & return & ¬
			"Drag them to the Trash in Finder instead." buttons {"OK"} default button "OK" with icon stop ¬
			with title "Uninstall " & appName
	end if
end run
