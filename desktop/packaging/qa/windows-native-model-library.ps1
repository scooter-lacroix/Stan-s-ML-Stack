# Sourced only by the exact owned-HWND installed product QA. No network is
# used, no existing model root is accepted, and raw account paths stay local.
function Find-ModelNamed {
    param ($ModelScope,[string[]]$Names,[string[]]$Kinds,[switch]$IncludeOffscreen)
    $matches = @()
    foreach ($name in $Names) {
        $condition = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::NameProperty,$name)
        foreach ($control in $ModelScope.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)) {
            $state=$control.Current
            if ($state.Name -ceq $name -and ($IncludeOffscreen -or -not $state.IsOffscreen) -and
                $Kinds -ccontains $state.ControlType.ProgrammaticName) { $matches += $control }
        }
    }
    if ($matches.Count -gt 1) { throw 'The expected visible owned Models control was ambiguous.' }
    if ($matches.Count -eq 1) { $matches[0] }
}

function Wait-ModelNamed {
    param ([string[]]$Names,[string[]]$Kinds,[string]$CurrentModelRoute)
    Wait-AppState {
        param($ExpectedNames,$ExpectedKinds,$ExpectedModelRoute)
        [RustyQaKeys]::AssertForeground($window)
        $checkedScope=if($ExpectedModelRoute){Find-OwnedRouteTitle $ExpectedModelRoute}else{$automation}
        if($null -ne $checkedScope){Find-ModelNamed $checkedScope $ExpectedNames $ExpectedKinds}
        [RustyQaKeys]::AssertForeground($window)
    } 'unique visible Models control' -AppStateArguments @($Names,$Kinds,$CurrentModelRoute)
}

# A rendered paragraph may be exposed as an exact Text name, or grouped
# with an unnamed readonly text range. Never read the Main or document.
$script:ModelTextRoles=@('ControlType.Text','ControlType.StatusBar','ControlType.Group','ControlType.Custom')
function ConvertTo-ModelLine([string] $Text) {
    return ($Text -creplace '[ \t\r\n]+',' ').Trim([char]32)
}

function Test-ModelDescendant {
    param ($Control,$ModelScope)
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    for($depth=0;$depth -lt 10 -and $null -ne $Control;$depth++){
        $Control=$walker.GetParent($Control)
        if($null -ne $Control -and $Control.Equals($ModelScope)){return $true}
    }
    return $false
}

function Test-ModelTextCandidate {
    param ($Control,$ModelScope,[string]$ExpectedLine)
    if (-not (Test-ModelDescendant $Control $ModelScope)) { return }
    $state=$Control.Current
    if ($state.IsOffscreen -or $state.IsPassword -or
        $script:ModelTextRoles -cnotcontains $state.ControlType.ProgrammaticName) { return }
    if ((ConvertTo-ModelLine $state.Name) -ceq $ExpectedLine) { return 'exact-name' }
    # Only a prequalified adjacent/ID-matched readonly candidate can reach
    # this path. Reject truncation, longer text, edits, and writable ranges.
    $provider=$null
    if (-not $Control.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern,[ref]$provider)) { return }
    $range=$provider.DocumentRange
    if ($null -eq $range) { return }
    $readOnly=$range.GetAttributeValue([System.Windows.Automation.TextPattern]::IsReadOnlyAttribute)
    if ($readOnly -isnot [bool] -or -not $readOnly) { return }
    $value=$range.GetText(192)
    if ($null -ne $value -and $value.Length -lt 192 -and (ConvertTo-ModelLine $value) -ceq $ExpectedLine) {
        return 'readonly-text'
    }
}

function Find-ModelNeighborLine {
    param ($ModelScope,$Anchor,[bool]$Before,[string]$ExpectedLine)
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    # Browser providers may keep or flatten surrounding divs. Inspect only
    # the immediately adjacent node across at most three wrapper levels.
    for($depth=0;$depth -lt 3 -and (Test-ModelDescendant $Anchor $ModelScope);$depth++){
        $near=if($Before){$walker.GetPreviousSibling($Anchor)}else{$walker.GetNextSibling($Anchor)}
        $match=Test-ModelTextCandidate $near $ModelScope $ExpectedLine
        if ($match) { return $match }
        $Anchor=$walker.GetParent($Anchor)
    }
}

function Find-ModelStatusLine {
    param ($Index,$Heading,[string]$ExpectedLine)
    $exact=Find-ModelNamed $Index @($ExpectedLine) $script:ModelTextRoles
    if($exact){return 'exact-name'}
    $id=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::AutomationIdProperty,'model-store-status')
    $candidates=$Index.FindAll([System.Windows.Automation.TreeScope]::Descendants,$id)
    if($candidates.Count -gt 1){throw 'The owned model status ID was ambiguous.'}
    if($candidates.Count -eq 1){
        return Test-ModelTextCandidate $candidates[0] $Index $ExpectedLine
    }
    return Find-ModelNeighborLine $Index $Heading $false $ExpectedLine
}

function Find-ModelIndex {
    param ($Route,$Action)
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $ancestor=$walker.GetParent($Action)
    $index=$null
    for($depth=0;$depth -lt 8 -and $null -ne $ancestor;$depth++){
        if($ancestor.Equals($Route)){return $index}
        $state=$ancestor.Current
        if(-not $state.IsOffscreen -and
            $state.ControlType.ProgrammaticName -cin @('ControlType.Group','ControlType.Pane','ControlType.Custom')){
            $named=$state.Name -ceq 'Installed models'
            # The real section is .model-index aria-labelledby=model-library-title.
            # The HTML class and heading AutomationId together retain that scope
            # if the provider supplies the section but not its computed Name.
            $sourceBacked=[string]::IsNullOrEmpty($state.Name) -and $state.ClassName -ceq 'model-index'
            if($named -or $sourceBacked){
                $heading=Find-ModelNamed $ancestor @('Installed models') @('ControlType.Text')
                if($null -ne $heading -and ($named -or $heading.Current.AutomationId -ceq 'model-library-title')){
                    if($null -ne $index){throw 'The installed model index was ambiguous.'}
                    $index=@{scope=$ancestor;heading=$heading;method=if($named){'named-region'}else{'source-class-title'}}
                }
            }
        }
        $ancestor=$walker.GetParent($ancestor)
    }
}

function Find-ModelReadError {
    param ($Route,$Retry)
    if($null -eq $Retry -or -not $Retry.Current.IsEnabled){return}
    $index=Find-ModelIndex $Route $retry
    if($null -eq $index){return}
    $errorLine='The local model library could not be read.'
    $exact=Find-ModelNamed $index.scope @($errorLine) $script:ModelTextRoles
    if($exact -or (Find-ModelNeighborLine $index.scope $retry $true $errorLine)){return $retry}
}

function Read-ModelEmptyWitness {
    param ([System.Collections.IDictionary]$ModelProof,[string]$Moment)
    $found=[ordered]@{route=$false;storage='unseen';index=$false;indexMethod='unseen';
        refresh='unseen';empty='unseen';zero='unseen';paired=$false}
    $ModelProof.emptyWitness[$Moment]=$found
    $ModelProof.stage=$Moment+'-owned-route'
    $route=Find-OwnedRouteTitle 'Model library'
    if($null -eq $route){return}
    $found.route=$true
    $ModelProof.stage=$Moment+'-native-storage'
    $storageText='Model files belong to this Windows app, not to a WSL distribution.'
    $knownNote=Find-ModelNamed $route @($storageText) $script:ModelTextRoles
    if($knownNote){$found.storage='exact-name'}
    else{
        $tabs=Find-ModelNamed $route @('Library views') @('ControlType.Group','ControlType.Custom')
        $method=Find-ModelNeighborLine $route $tabs $true $storageText
        if($method){$found.storage=$method}
    }
    if($found.storage -ceq 'unseen'){return}
    $ModelProof.stage=$Moment+'-refresh-action'
    $refresh=Find-ModelNamed $route @('Refresh library') @('ControlType.Button') -IncludeOffscreen
    if($null -eq $refresh){
        $found.refresh='missing'
        $retry=Find-ModelNamed $route @('Retry local library') @('ControlType.Button')
        if($retry){
            $ModelProof.stage=$Moment+'-unpaired-retry'
            if(Find-ModelReadError $route $retry){$ModelProof.stage=$Moment+'-store-read-error'}
        }else{
            $loadingText='Checking your local model library'+[char]0x2026
            $loading=Find-ModelNamed $route @($loadingText) $script:ModelTextRoles
            if($loading -and (Find-ModelIndex $route $loading)){$ModelProof.stage=$Moment+'-store-loading'}
        }
        return
    }
    if($refresh.Current.IsOffscreen){$found.refresh='offscreen';return}
    if(-not $refresh.Current.IsEnabled){$found.refresh='disabled';return}
    $found.refresh='ready'
    $ModelProof.stage=$Moment+'-installed-index'
    $index=Find-ModelIndex $route $refresh
    if($null -eq $index){return}
    $found.index=$true
    $found.indexMethod=$index.method
    $emptyText='No managed model files are recorded here. Start by finding a model in the marketplace.'
    $separator=[char]0x00b7
    $zeroText="Page 1 $separator 0 models shown $separator 0 B in listed files"
    $named=Find-ModelNamed $index.scope @($emptyText) $script:ModelTextRoles
    $method=if($named){'exact-name'}else{Find-ModelNeighborLine $index.scope $refresh $true $emptyText}
    if($method){$found.empty=$method}
    $method=Find-ModelStatusLine $index.scope $index.heading $zeroText
    if($method){$found.zero=$method}
    if($found.empty -ceq 'unseen'){$ModelProof.stage=$Moment+'-empty-copy';return}
    if($found.zero -ceq 'unseen'){$ModelProof.stage=$Moment+'-zero-status';return}
    $ModelProof.stage=$Moment+'-paired-empty'
    # Keep both readings in a single foreground/current-route sample. If
    # the results subtree was replaced during the read, no state is proved.
    $stillRoute=Find-OwnedRouteTitle 'Model library'
    if($null -eq $stillRoute -or -not $stillRoute.Equals($route)){return}
    $stillRefresh=Find-ModelNamed $stillRoute @('Refresh library') @('ControlType.Button')
    if($null -eq $stillRefresh -or -not $stillRefresh.Equals($refresh) -or -not $stillRefresh.Current.IsEnabled){return}
    $stillIndex=Find-ModelIndex $stillRoute $stillRefresh
    if($null -eq $stillIndex -or -not $stillIndex.scope.Equals($index.scope) -or
        -not $stillIndex.heading.Equals($index.heading) -or $stillIndex.method -cne $index.method){return}
    $found.paired=$true
    return $true
}

function Invoke-ModelNativeClick {
    param ([string[]]$Names,[string[]]$Kinds,[string]$CurrentModelRoute)
    $target = Wait-ModelNamed $Names $Kinds $CurrentModelRoute
    $point = Find-VerifiedControlPoint $target $target.Current.Name
    [RustyQaKeys]::ClickOwnedPoint($window,$point.x,$point.y)
}

function Assert-PlainModelParent {
    param ([string]$Path)
    $directory = [IO.DirectoryInfo]::new($Path)
    while ($null -ne $directory) {
        if (-not $directory.Exists -or
            ($directory.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw 'A model QA directory was missing or redirected.'
        }
        $directory = $directory.Parent
    }
}

function Assert-ModelEmpty {
    param ([System.Collections.IDictionary]$Proof,[string]$Moment)
    $null=Wait-AppState {
        param($currentProof,$emptyMoment)
        [RustyQaKeys]::AssertForeground($window)
        $witness=Read-ModelEmptyWitness $currentProof $emptyMoment
        [RustyQaKeys]::AssertForeground($window)
        $witness
    } 'paired current owned Models empty state' -AppStateArguments @($Proof,$Moment)
}

function Read-InstalledModelShellDiagnostic {
    try {
        [RustyQaKeys]::AssertForeground($window)
        if (-not ('RustyQaModelStorage' -as [type])) {
            Add-Type -Path (Join-Path $PSScriptRoot 'windows-native-model-storage-diagnostic.cs')
        }
        $result=[RustyQaModelStorage]::ProbeOwnedModelShell($window,[uint32]$AppPid)
        [RustyQaKeys]::AssertForeground($window)
        return $result
    } catch { return @{status='unavailable'} }
}

function Test-ModelFreshShellDiagnostic($Check) {
    return $null -ne $Check -and $Check.status -ceq 'observed' -and
        $Check.knownAncestors -ceq 'plain-directory-chain' -and
        $Check.appDirectory -ceq 'plain-directory' -and $Check.modelDirectory -ceq 'missing' -and
        $Check.descriptor -ceq 'readable' -and $Check.appOwner -ceq 'current-account' -and
        $Check.appGrants -ceq 'trusted-grants-only' -and
        $Check.appFreshAcl -ceq 'protected-explicit-owner-grant'
}

function Assert-ModelOwnedMarker($Handle) {
    # Inspect our retained disposable handle, not whatever may now be at a path.
    if ($Handle.Length -ne 1) { throw 'The owned model QA marker changed shape.' }
    $Handle.Position=0
    if ($Handle.ReadByte() -ne 0x52) { throw 'The owned model QA marker changed bytes.' }
}

function Invoke-InstalledModelLibrary {
    $proof = [ordered]@{schema=1;route='ModelsOnly';status='blocked';stage='hosted-private-account';
        modelDownload=$false;selectedWslTested=$false;inference=$false;emptyWitness=[ordered]@{}}
    $fixture=$null
    try {
        if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT -or
            $env:GITHUB_ACTIONS -cne 'true' -or $env:RUNNER_ENVIRONMENT -cne 'github-hosted' -or
            $env:RUNNER_OS -cne 'Windows' -or $env:GITHUB_REPOSITORY -ine 'scooter-lacroix/Stan-s-ML-Stack' -or
            $env:GITHUB_JOB -cne 'windows-native-ui' -or $env:RUSTY_QA_MODEL_LIBRARY -cne '1' -or
            -not [IO.Directory]::Exists($env:RUNNER_TEMP)) { return $proof }
        $proof.stage='native-known-folder'
        $known=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData,
            [Environment+SpecialFolderOption]::DoNotVerify)
        if ($known -notmatch '^[A-Z]:[\\/]' -or -not [IO.Path]::IsPathRooted($known)) { return $proof }
        # Inspect no model records. The fixed-leaf diagnostic does not read an
        # ACL if any model directory, file or unresolved leaf occupies the path.
        $proof.stage='initial-fresh-shell-unverified'
        $proof.initialStorageDiagnostic=Read-InstalledModelShellDiagnostic
        if (-not (Test-ModelFreshShellDiagnostic $proof.initialStorageDiagnostic)) { return $proof }
        Assert-PlainModelParent $known
        $appData=Join-Path $known 'io.github.scooterlacroix.RustyStack'
        $modelRoot=Join-Path $appData 'models-v1'
        $proof.stage='installed-inference-menu'
        Invoke-ModelNativeClick @('Inference') @('ControlType.Button','ControlType.CheckBox','ControlType.TreeItem','ControlType.Group')
        $proof.stage='installed-model-link'
        Invoke-ModelNativeClick @('Model library Manage your local model files','Model library') @('ControlType.Hyperlink')
        $proof.stage='installed-model-library-route'
        $null=Wait-AppState {
            [RustyQaKeys]::AssertForeground($window)
            $route=Find-OwnedRouteTitle 'Model library'
            [RustyQaKeys]::AssertForeground($window)
            $route
        } 'real Models page heading'
        try { Assert-ModelEmpty $proof 'initial' } catch {
            if ($proof.stage -ceq 'initial-store-read-error') {
                # Observe only this opted-in owned installed process and its
                # fixed fresh namespace, before any marker or other write.
                $proof.initialStorageDiagnostic=Read-InstalledModelShellDiagnostic
            }
            throw
        }
        $proof.initialEmptyBeforeMarker=$true
        $proof.stage='pre-marker-fresh-shell-unverified'
        $proof.preMarkerStorageDiagnostic=Read-InstalledModelShellDiagnostic
        if (-not (Test-ModelFreshShellDiagnostic $proof.preMarkerStorageDiagnostic)) { return $proof }
        # Exactly models-v1, never the shared shell itself. Confirm its parent
        # again because this temporary write uses the precise fixed known path.
        Assert-PlainModelParent $appData
        $proof.stage='disposable-known-folder-challenge'
        $proof.challengeLeaf='model-directory'
        $fixture=[IO.FileStream]::new(
            $modelRoot,[IO.FileMode]::CreateNew,[IO.FileAccess]::ReadWrite,
            ([IO.FileShare]::Read -bor [IO.FileShare]::Delete),256,[IO.FileOptions]::DeleteOnClose)
        $fixture.WriteByte(0x52)
        $fixture.Flush()
        Assert-ModelOwnedMarker $fixture
        $proof.stage='real-private-store-error'
        Invoke-ModelNativeClick @('Refresh library') @('ControlType.Button') 'Model library'
        $null=Wait-AppState {
            [RustyQaKeys]::AssertForeground($window)
            $errorRoute=Find-OwnedRouteTitle 'Model library'
            if($null -eq $errorRoute){return}
            $retry=Find-ModelNamed $errorRoute @('Retry local library') @('ControlType.Button')
            $actualError=Find-ModelReadError $errorRoute $retry
            [RustyQaKeys]::AssertForeground($window)
            $actualError
        } 'current owned Models error and retry'
        Assert-ModelOwnedMarker $fixture
        $proof.markerBytesUnchanged=$true
        $fixture.Dispose()
        $fixture=$null
        $proof.stage='post-marker-fresh-shell-unverified'
        $proof.postMarkerStorageDiagnostic=Read-InstalledModelShellDiagnostic
        if (-not (Test-ModelFreshShellDiagnostic $proof.postMarkerStorageDiagnostic)) { return $proof }
        $proof.stage='real-private-empty-retry'
        Invoke-ModelNativeClick @('Retry local library') @('ControlType.Button') 'Model library'
        Assert-ModelEmpty $proof 'retry'
        $proof.stage='native-marketplace-no-search'
        Invoke-ModelNativeClick @('Browse marketplace') @('ControlType.Hyperlink') 'Model library'
        $proof.stage='installed-model-marketplace-route'
        $null=Wait-AppState {
            [RustyQaKeys]::AssertForeground($window)
            $route=Find-OwnedRouteTitle 'Model marketplace'
            [RustyQaKeys]::AssertForeground($window)
            $route
        } 'real Marketplace page heading'
        $proof.stage='native-marketplace-no-search'
        $null=Wait-ModelNamed @('Find models') @('ControlType.Button') 'Model marketplace'
        Invoke-ModelNativeClick @('Open model library') @('ControlType.Hyperlink') 'Model marketplace'
        Assert-ModelEmpty $proof 'return'
        $proof.stage='final-fresh-shell-unverified'
        $proof.finalStorageDiagnostic=Read-InstalledModelShellDiagnostic
        if (-not (Test-ModelFreshShellDiagnostic $proof.finalStorageDiagnostic)) { return $proof }
        $proof.status='verified'
        $proof.stage='complete'
        $proof.menu='owned-native-input'
        $proof.storageScope='known-folder-windows-local-app-data'
        $proof.expectedStoreReadRefused=$true
        $proof.recoveredEmptyCount=0
        $proof.storeCreatedOnRead=$false
        $proof.marketplace='form-present-no-search-submitted'
        return $proof
    } catch {
        # Do not persist PowerShell errors, Win32 paths, UIA or user data.
        return $proof
    } finally {
        if ($null -ne $fixture) { $fixture.Dispose() }
    }
}
