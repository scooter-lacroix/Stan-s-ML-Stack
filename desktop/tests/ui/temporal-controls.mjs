// Browser-only coverage of the exact renderer ABI. The native acceptance uses
// the installed process and real file dialogs, never this bridge.
import assert from "node:assert/strict";

const generation="generation-0XusDRa5vNG21EI9";
const name="AMDNR image stages";
const native={schema:1,components:[{
  id:"amd-nr-stage",name,version:"fixture",category:"Gaming",summary:"Offline image processing fixture.",
  verification:"Check WARP or an independent physical adapter.",imageKinds:["mix","transfer","residual","temporal","ignored"],
}]};
const finding={id:"amd-nr-stage",status:"present",selectionRevision:"initial",location:"C:/Fixture/Stage",managedGeneration:generation};
const first={mode:"reset",depth:"normal",alpha:.65,cap:.25,jitterX:0,jitterY:0};
const second={mode:"carry-forward",depth:"reversed",alpha:.5,cap:0,jitterX:-1.25,jitterY:2.5};

export async function verifyTemporalStage({newPage,origin,audit,noOverflow}) {
  for (const [width,settings] of [[340,first],[1150,second]]) {
    const page=await newPage({viewport:{width,height:660},reducedMotion:"reduce",forcedColors:width===340?"active":"none"},{
      platform:"windows",native,nativeFindings:[finding],
      nativeImageResults:[{ok:true,summary:"Owned browser fixture; no real GPU ran.",
        detail:"Fixture lists colour.pfm and history.pfm.",location:"C:/Fixture/New pair"}]
    });
    const calls=()=>page.evaluate(()=>window.fixtureCalls.filter(([command])=>command==="windows_native_image"));
    try {
      await page.goto(origin+"/#components");
      await page.getByRole("button",{name,exact:true}).click();
      const stage=page.getByRole("region",{name,exact:true});
      await stage.waitFor();
      assert.equal(await stage.getByRole("button",{name:"Use native graphics stage"}).count(),0);
      await page.getByRole("button",{name:"Check this PC",exact:true}).click();
      await stage.getByText("Detected",{exact:true}).waitFor();
      await stage.getByRole("button",{name:"Verify "+name,exact:true}).click();
      const open=stage.getByRole("button",{name:"Use native graphics stage",exact:true});
      await open.click();
      const modal=page.getByRole("dialog",{name:"Use native graphics stage",exact:true});
      const kind=modal.getByLabel("Operation",{exact:true});
      assert.deepEqual(await kind.evaluate(el=>[...el.options].map(item=>item.value)),["mix","transfer","residual","temporal"]);
      await kind.selectOption({label:"Stabilize correction across frames"});
      const mode=modal.getByLabel("Frame history",{exact:true});
      const depth=modal.getByLabel("Depth convention",{exact:true});
      const alpha=modal.getByLabel("History weight",{exact:true});
      const cap=modal.getByLabel("Correction limit",{exact:true});
      const x=modal.getByLabel("Horizontal jitter (pixels)",{exact:true});
      const y=modal.getByLabel("Vertical jitter (pixels)",{exact:true});
      const apply=modal.getByRole("button",{name:"Choose temporal files",exact:true});
      assert.deepEqual(await Promise.all([mode,depth,alpha,cap,x,y].map(item=>item.inputValue())),["reset","normal","0.65","0.25","0","0"]);
      await modal.getByText(/new folder contains the edited colour and zeroed history/).waitFor();
      assert.equal(await modal.getByRole("textbox").count(),0,"The renderer has no file/path inputs");
      assert.equal(await modal.getByLabel("Denoised brightness").isVisible(),false);
      assert.equal(await modal.getByRole("option",{name:"Direct3D GPU (not verified)",exact:true}).isDisabled(),true);
      for (const [control,bad,restore] of [[alpha,"1.01","0.65"],[cap,"-0.01","0.25"],[x,"-4.01","0"],[y,"4.01","0"]]) {
        await control.fill(bad);
        await apply.click();
        assert.deepEqual(await calls(),[],"Invalid controls must not open Windows file dialogs");
        await control.fill(restore);
      }
      await page.evaluate(()=>document.querySelector("dialog [data-native-action=apply]").click());
      assert.deepEqual(await calls(),[],"Scripted clicks cannot approve file dialogs");
      if (settings.mode==="carry-forward") {
        await mode.selectOption("carry-forward");
        await modal.getByText(/previous guide and previous history.pfm/).waitFor();
        await depth.selectOption("reversed");
        await alpha.fill(String(settings.alpha));
        await cap.fill(String(settings.cap));
        await x.fill(String(settings.jitterX));
        await y.fill(String(settings.jitterY));
      }
      await audit(page,"Windows temporal controls at "+width+" CSS px");
      await noOverflow(page,"Windows temporal controls at "+width+" CSS px");
      await apply.focus();
      await page.keyboard.press("Enter");
      const result=page.getByRole("region",{name:"Last native operation",exact:true});
      await result.getByText("New temporal result folder saved",{exact:true}).waitFor();
      await page.locator("#announcement").getByText("New temporal result folder saved.",{exact:true}).waitFor();
      await result.getByText("C:/Fixture/New pair",{exact:true}).waitFor();
      assert.deepEqual(await calls(),[["windows_native_image",{generation,selectionRevision:"initial",kind:"temporal",backend:"warp",settings}]]);
    } finally { await page.close(); }
  }
}

export async function verifyTemporalAdapterRevocation({newPage,origin}) {
  const page=await newPage({viewport:{width:1000,height:690}},{platform:"windows",native,nativeFindings:[finding],
    nativeImageResults:[{error:"Fixture: invalid PFM header."},{
      ok:false,summary:"The verified Direct3D adapter is no longer available.",
      detail:"Verify Direct3D GPU again before selecting it. No files were saved and no reinstall is needed.",
      invalidatedGraphicsBackend:"hardware",managedGeneration:generation
    }]
  });
  try {
    await page.goto(origin+"/#components");
    await page.getByRole("button",{name,exact:true}).click();
    const stage=page.getByRole("region",{name,exact:true});
    const checkHardware=stage.getByRole("button",{name:"Verify Direct3D GPU",exact:true});
    const open=stage.getByRole("button",{name:"Use native graphics stage",exact:true});
    const result=page.getByRole("region",{name:"Last native operation",exact:true});
    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await stage.getByText("Detected",{exact:true}).waitFor();
    await stage.getByRole("button",{name:"Verify "+name,exact:true}).click();
    await checkHardware.click();
    await stage.getByText("Direct3D GPU verified",{exact:true}).waitFor();
    async function dispatch() {
      await open.click();
      const dialog=page.getByRole("dialog",{name:"Use native graphics stage",exact:true});
      await dialog.getByLabel("Operation",{exact:true}).selectOption("temporal");
      await dialog.getByLabel("Processing device",{exact:true}).selectOption("hardware");
      await dialog.getByRole("button",{name:"Choose temporal files",exact:true}).click();
    }
    await dispatch();
    await result.getByText(/invalid PFM header/).waitFor();
    await stage.getByText("Direct3D GPU verified",{exact:true}).waitFor();
    await dispatch();
    await result.getByText(/no reinstall is needed/).waitFor();
    assert.equal(await stage.getByText("Direct3D GPU verified",{exact:true}).count(),0);
    await stage.getByText("WARP (software) verified",{exact:true}).waitFor();
    await open.click();
    const dialog=page.getByRole("dialog",{name:"Use native graphics stage",exact:true});
    assert.equal(await dialog.getByLabel("Processing device",{exact:true}).inputValue(),"warp");
    assert.equal(await dialog.getByRole("option",{name:"Direct3D GPU (not verified)",exact:true}).isDisabled(),true);
    await page.keyboard.press("Escape");
    await checkHardware.click();
    await stage.getByText("Direct3D GPU verified",{exact:true}).waitFor();
    await open.click();
    assert.equal(await dialog.getByRole("option",{name:"Direct3D GPU",exact:true}).isDisabled(),false);
    const operations=await page.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="windows_native_apply"));
    assert.deepEqual(operations,["warp","hardware","hardware"].map(backend=>[
      "windows_native_apply",{id:finding.id,operation:"verify",generation,selectionRevision:finding.selectionRevision,backend},
    ]));
  } finally { await page.close(); }
}
