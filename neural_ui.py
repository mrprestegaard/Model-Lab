"""Streamlit UI for independent, explicitly requested neural network training."""
from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix
from neural import (NetworkConfig, ROW_CAPS, MAX_EPOCHS, MAX_ENCODED, MAX_PARAMS,
                    MAX_WORK, MAX_SECONDS, VAL_CAP, train_network)
from performance import read_csv_bounded, plot_positions, BATCH_ROWS
from feature_ui import manual_raw_values

PURPLE, SOFT, PLUM = "#7854AD", "#A98AD8", "#30243F"
NN_PREDICTION_ROWS = 20000

def clear_nn():
    for key in ("nn_result","nn_manual","nn_batch"):
        st.session_state.pop(key,None)

def output_rows(result,rows):
    out=rows.copy()
    names=["prediction"]+[f"probability_{c}" for c in result.encoder.classes_] if result.encoder is not None else ["prediction"]
    if any(n in out for n in names):
        raise ValueError("Remove pre-existing prediction/probability output columns before scoring.")
    engineered=result.feature_engineer.transform(rows)
    for rule in result.feature_engineer.active_rules_:
        out[rule.name]=engineered[rule.name]
    out["prediction"]=result.predict(rows)
    if result.encoder is not None:
        p=result.predict(rows,probability=True)
        for i,c in enumerate(result.encoder.classes_):
            out[f"probability_{c}"]=p[:,i]
    return out

def architecture(result,figure,show_figure):
    sizes=[result.encoded_features,*result.config.layers,
           len(result.encoder.classes_) if result.encoder is not None and len(result.encoder.classes_)>2 else 1]
    labels=["Encoded input",*(f"Hidden {i+1}" for i in range(len(result.config.layers))),"Output"]
    fig,ax=figure("Trained network architecture",figsize=(9,4))
    xs=np.linspace(.1,.9,len(sizes))
    ys=[np.linspace(.20,.77,min(n,8)) if n>1 else np.array([.485]) for n in sizes]
    for i in range(len(xs)-1):
        for a in ys[i]:
            for b in ys[i+1]:
                ax.plot([xs[i],xs[i+1]],[a,b],color=SOFT,alpha=.18,lw=.65)
    for i,(x,points) in enumerate(zip(xs,ys)):
        ax.scatter(np.full(len(points),x),points,s=85,c=PURPLE if i not in (0,len(xs)-1) else SOFT,
                   edgecolors=PLUM,linewidths=.6,zorder=3)
        ax.text(x,.11,labels[i],ha="center",fontsize=9,color=PLUM)
        ax.text(x,.89,f"{sizes[i]:,} units",ha="center",fontsize=10,color=PLUM,weight="bold")
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    show_figure(fig,"nn_architecture")
    st.caption("Representative nodes only; the labels show the actual layer sizes. Input width includes categorical encoding.")

def render_nn(df,target,features,task,test,seed,context,traditional,
              figure,show_figure,table,metric_grid,safe_csv,*,feature_rules=()):
    st.header("Neural Network Studio")
    st.caption("Build a small feedforward network for your selected classification or regression problem. No neural network trains automatically.")
    st.info("Uses the applied dataset configuration above. "
            "Neural training has its own row and epoch limits; traditional models do not need to be trained first.")
    with st.expander("What does a neural network do?"):
        st.write("A network learns weighted combinations of the input features in successive hidden layers. "
                 "Activation functions introduce nonlinear behavior. Each epoch passes through the training sample once. "
                 "The learning rate controls update size; validation loss helps detect deteriorating generalization. "
                 "Neural networks are not always better than simpler models, especially for tabular data.")
    st.subheader("Design your network")
    draft=st.session_state.get("nn_config_draft", NetworkConfig())
    a,b,c=st.columns(3)
    with a:
        n=st.slider("Hidden layers",1,3,len(draft.layers),key="nn_layer_count",help="More layers can learn more complex patterns but add computation.")
        layers=tuple(st.slider(f"Neurons — layer {i+1}",4,64,draft.layers[i] if i<len(draft.layers) else 16,4,key=f"nn_width_{i}") for i in range(n))
        activation=st.selectbox("Activation",["relu","tanh","logistic"],format_func=lambda x:{"relu":"ReLU","tanh":"Tanh","logistic":"Sigmoid"}[x],index=["relu","tanh","logistic"].index(draft.activation),key="nn_activation")
    with b:
        row_cap=st.selectbox("Maximum training rows",ROW_CAPS,index=list(ROW_CAPS).index(draft.row_cap),format_func=lambda x:f"{x:,}",key="nn_rows",
                             help="Only the neural training sample is capped, after holdout and validation splitting.")
        epochs=st.slider("Maximum epochs",1,MAX_EPOCHS,draft.epochs,key="nn_epochs")
        batch_size=st.selectbox("Batch size",[64,128,256,512],index=[64,128,256,512].index(draft.batch_size),key="nn_batch_size")
    with c:
        learning_rate=st.selectbox("Learning rate",[.0001,.0005,.001,.005,.01],index=[.0001,.0005,.001,.005,.01].index(draft.learning_rate),key="nn_lr")
        alpha=st.selectbox("L2 regularization",[0.,.0001,.001,.01,.1],index=[0.,.0001,.001,.01,.1].index(draft.alpha),key="nn_alpha")
        early=st.checkbox("Early stopping",value=draft.early_stopping,key="nn_early",help="Stop after five epochs without meaningful validation improvement; restore the lowest validation-loss checkpoint.")
        st.caption("Optimizer: Adam · CPU only")
    config=NetworkConfig(layers=layers,activation=activation,learning_rate=learning_rate,epochs=epochs,
                         batch_size=batch_size,row_cap=row_cap,alpha=alpha,early_stopping=early)
    st.session_state.nn_config_draft=config
    st.caption(f"Resource safeguards: up to {MAX_ENCODED} encoded inputs, {MAX_PARAMS:,} parameters, "
               f"{VAL_CAP:,} validation rows, one native compute thread, a row × parameter × epoch work budget, "
               f"and a {MAX_SECONDS}-second soft training budget checked between epochs. Holdout scoring adds time.")
    st.caption("Training and validation use separate rows from the original training partition; the full holdout is reserved until the final model is selected.")
    x,z=st.columns(2)
    with x:
        run=st.button("Train neural network",type="primary",disabled=not features,key="nn_train",width="stretch")
    with z:
        if st.button("Clear neural network / free memory",key="nn_clear",width="stretch"):
            clear_nn()
    if run:
        clear_nn()
        bar=st.progress(0,text="Preparing neural network…")
        try:
            with st.spinner("Training neural network…"):
                def update(epoch,total,tl,vl):
                    bar.progress(epoch/total,text=f"Epoch {epoch}/{total} · training loss {tl:.4f} · validation loss {vl:.4f}")
                result=train_network(df,target,features,task,test,seed,config,progress=update,feature_rules=feature_rules)
                st.session_state.nn_result=(context,result)
            bar.progress(1.0,text="Neural network training and holdout evaluation complete.")
        except (ValueError, FloatingPointError) as exc:
            bar.empty()
            st.error(str(exc))
        except Exception as exc:
            bar.empty()
            st.error(f"Neural network training failed: {type(exc).__name__}")
    saved=st.session_state.get("nn_result")
    if not saved or saved[0]!=context:
        st.info("Configure a small network and click Train neural network to see loss curves, performance and predictions.")
        return
    r=saved[1]
    if r.config!=config:
        st.warning("Settings have changed. Results below belong to the previously trained network. Train again to apply the new settings.")
    st.subheader("Training results")
    st.success(r.stop_reason)
    metric_grid([("Training rows",f"{r.train_rows:,}"),("Validation rows",f"{r.validation_rows:,}"),
                 ("Holdout rows",f"{len(r.holdout_actual):,}"),("Epochs completed",len(r.history)),
                 ("Selected epoch",r.best_epoch),("Elapsed time",f"{r.seconds:.2f} s"),
                 ("Encoded inputs",r.encoded_features),("Trainable parameters",f"{r.parameters:,}"),
                 ("Hidden layers"," → ".join(map(str,r.config.layers)))])
    architecture(r,figure,show_figure)
    loss_label="Log loss" if r.encoder is not None else "Mean squared error (standardized target)"
    fig,ax=figure("Training and validation loss","Epoch",loss_label)
    ax.plot(r.history.Epoch,r.history["Training loss"],color=SOFT,label="Training")
    ax.plot(r.history.Epoch,r.history["Validation loss"],color=PURPLE,label="Validation")
    ax.axvline(r.best_epoch,color=PLUM,linestyle="--",lw=1,label="Selected epoch")
    ax.legend()
    show_figure(fig,"nn_loss")
    st.caption(f"Training loss measured consistently on {r.loss_sample_rows:,} training rows; validation loss uses {r.validation_rows:,} distinct rows. "
               "Lower is better. Falling training loss with rising validation loss can signal overfitting. "
               "Regression loss uses standardized target units, while holdout errors are in original units.")
    st.download_button("Export learning history",safe_csv(r.history),"nn_learning_history.csv",key="nn_history_csv",on_click="ignore")
    st.subheader("Holdout performance")
    table(pd.DataFrame([r.metrics]).round(4),hide_index=True)
    if r.encoder is not None:
        labels=np.arange(len(r.encoder.classes_))
        cm=confusion_matrix(r.holdout_actual,r.holdout_predicted,labels=labels)
        fig,ax=figure("Neural network confusion matrix","Predicted","Actual")
        img=ax.imshow(cm,cmap="Purples"); ax.grid(False)
        ax.set_xticks(labels,r.encoder.classes_,rotation=45,ha="right")
        ax.set_yticks(labels,r.encoder.classes_)
        if len(labels)<=12:
            for i,j in np.ndindex(cm.shape):
                ax.text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()*.55 else PLUM,fontsize=8)
        fig.colorbar(img,ax=ax,label="Count")
        show_figure(fig,"nn_confusion")
    else:
        idx=plot_positions(len(r.holdout_actual),seed=seed)
        y,p=r.holdout_actual,r.holdout_predicted
        fig,ax=figure("Neural network: actual vs. predicted","Actual","Predicted")
        ax.scatter(y[idx],p[idx],color=PURPLE,alpha=.5,s=16)
        lo,hi=min(y.min(),p.min()),max(y.max(),p.max())
        ax.plot([lo,hi],[lo,hi],"--",color=PLUM)
        show_figure(fig,"nn_actual_predicted")
        st.caption(f"Plot shows {len(idx):,} points; metrics use the entire holdout.")
    if traditional is not None and traditional[0][:len(context)]==context:
        m=traditional[1][0]
        common=[k for k in r.metrics if k in m.columns]
        comp=pd.concat([m[["Model",*common]],pd.DataFrame([{"Model":"Neural network",**{k:r.metrics[k] for k in common}}])],ignore_index=True)
        st.subheader("Compare with your traditional models")
        table(comp.round(4),hide_index=True)
        st.caption("Same holdout split, but training sample sizes and validation strategies can differ. Comparing repeatedly makes holdout results exploratory; reserve an independent final test set.")
    else:
        st.caption("Train traditional models in Train Models using the same dataset, features, seed and holdout to show a side-by-side comparison.")
    st.subheader("Generate neural network predictions")
    st.info("Provide original input fields; fitted feature transformations are automatically applied before prediction.")
    st.caption("Required original fields: "+", ".join(r.features))
    fitted_recipe=r.feature_engineer.describe()
    if len(fitted_recipe):
        with st.expander("Fitted neural feature transformations"):
            table(fitted_recipe,hide_index=True)
    methods=["Manual input","Batch CSV"]
    method=st.radio("Neural prediction method",methods,index=methods.index(st.session_state.get("nn_method_choice","Manual input")),horizontal=True,key="nn_predict_method")
    st.session_state.nn_method_choice=method
    if method=="Manual input":
        with st.form("nn_manual_form"):
            values=manual_raw_values(df,r.features,"nn_raw_input")
            submitted=st.form_submit_button("Generate neural prediction",type="primary")
        if submitted:
            st.session_state.pop("nn_manual",None)
            try:
                st.session_state.nn_manual=output_rows(r,pd.DataFrame([values]))
            except Exception as exc:
                st.error(str(exc) if isinstance(exc,ValueError) else f"Prediction failed: {type(exc).__name__}")
        out=st.session_state.get("nn_manual")
        if out is not None:
            st.metric("Predicted outcome",str(out["prediction"].iloc[0]))
            st.caption("Visual created using ModelLab")
            table(out,hide_index=True)
            st.download_button("Export neural prediction",safe_csv(out),"nn_prediction.csv",key="nn_manual_export",on_click="ignore")
    else:
        st.download_button("Download input template",safe_csv(df[list(r.features)].head(5)),"nn_template.csv",key="nn_template",on_click="ignore")
        new=st.file_uploader(f"Prediction CSV (up to {NN_PREDICTION_ROWS:,} rows)",type="csv",key="nn_pred_upload",
                             on_change=lambda:st.session_state.pop("nn_batch",None))
        if new is not None and st.button("Generate neural batch predictions",type="primary",key="nn_batch_run"):
            st.session_state.pop("nn_batch",None)
            try:
                with st.spinner("Scoring batches…"):
                    rows=read_csv_bounded(new,max_rows=NN_PREDICTION_ROWS,min_columns=1)
                    buf=BytesIO()
                    preview=None
                    for off in range(0,len(rows),BATCH_ROWS):
                        out=output_rows(r,rows.iloc[off:off+BATCH_ROWS])
                        if preview is None: preview=out.head(100).copy()
                        buf.write(safe_csv(out,header=(off==0)).encode("utf-8"))
                        if buf.tell()>60*1024**2:
                            raise ValueError("Export exceeds 60 MiB; split the input.")
                    st.session_state.nn_batch=(preview,buf.getvalue(),len(rows))
            except Exception as exc:
                st.error(str(exc) if isinstance(exc,ValueError) else f"Prediction failed: {type(exc).__name__}")
        batch=st.session_state.get("nn_batch")
        if batch is not None:
            st.success(f"Generated {batch[2]:,} predictions.")
            table(batch[0],hide_index=True)
            st.download_button("Export neural batch predictions",batch[1],"nn_predictions.csv",key="nn_batch_export",on_click="ignore")
